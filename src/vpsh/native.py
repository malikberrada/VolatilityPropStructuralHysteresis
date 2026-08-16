from __future__ import annotations

import os
from pathlib import Path
import numpy as np

# Python >= 3.8 on Windows uses an explicit DLL search path for dependencies of
# imported extension modules.  A CUDA-enabled _native.pyd therefore needs the
# CUDA Toolkit's bin directory registered before importing it.
_DLL_DIRECTORY_HANDLES: list[object] = []
_DLL_DIRECTORIES: list[str] = []
_NATIVE_IMPORT_ERROR: str | None = None


def _version_key(path: Path) -> tuple[int, ...]:
    name = path.name.lower().lstrip("v")
    parts: list[int] = []
    for token in name.split("."):
        try:
            parts.append(int(token))
        except ValueError:
            break
    return tuple(parts) or (0,)


def _candidate_cuda_bins() -> list[Path]:
    if os.name != "nt":
        return []

    candidates: list[Path] = []

    # Explicit Toolkit roots first.
    for key in ("CUDA_HOME", "CUDA_PATH"):
        value = os.environ.get(key)
        if value:
            candidates.append(Path(value) / "bin")

    # CUDA installer commonly creates CUDA_PATH_Vxx_x variables too.
    for key, value in os.environ.items():
        if key.upper().startswith("CUDA_PATH_V") and value:
            candidates.append(Path(value) / "bin")

    # Existing PATH entries can already point at CUDA/bin.
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if entry:
            p = Path(entry)
            if "cuda" in str(p).lower():
                candidates.append(p)

    # Standard NVIDIA Toolkit installation directory.
    roots = [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        / "NVIDIA GPU Computing Toolkit" / "CUDA",
        Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"),
    ]
    toolkit_dirs: list[Path] = []
    for root in roots:
        if root.exists():
            toolkit_dirs.extend(p for p in root.glob("v*") if p.is_dir())
    for toolkit in sorted(set(toolkit_dirs), key=_version_key, reverse=True):
        candidates.append(toolkit / "bin")

    # Keep order, remove duplicates/nonexistent directories.
    out: list[Path] = []
    seen: set[str] = set()
    for p in candidates:
        try:
            p = p.expanduser().resolve()
        except Exception:
            continue
        key = os.path.normcase(str(p))
        if key not in seen and p.is_dir():
            seen.add(key)
            out.append(p)
    return out


def _register_windows_dll_directories() -> None:
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    for directory in _candidate_cuda_bins():
        try:
            handle = os.add_dll_directory(str(directory))
        except (FileNotFoundError, OSError):
            continue
        # Handles must remain alive while the extension is loaded/used.
        _DLL_DIRECTORY_HANDLES.append(handle)
        _DLL_DIRECTORIES.append(str(directory))


_register_windows_dll_directories()

try:
    from . import _native as _n
except Exception as exc:  # expose this in backend_info instead of swallowing it
    _n = None
    _NATIVE_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


def backend_info() -> dict:
    if _n is None:
        d = {
            "native_loaded": False,
            "cuda_compiled": False,
            "cuda_available": False,
            "openmp": False,
        }
        if _NATIVE_IMPORT_ERROR:
            d["native_import_error"] = _NATIVE_IMPORT_ERROR
        if _DLL_DIRECTORIES:
            d["dll_directories"] = list(_DLL_DIRECTORIES)
        return d
    d = dict(_n.backend_info())
    d["native_loaded"] = True
    if _DLL_DIRECTORIES:
        d["dll_directories"] = list(_DLL_DIRECTORIES)
    return d


def rogers_satchell(open_, high, low, close, prefer_cuda: bool = True) -> np.ndarray:
    arrays = [np.ascontiguousarray(x, dtype=np.float32) for x in (open_, high, low, close)]
    if _n is not None:
        return np.asarray(_n.rogers_satchell(*arrays, prefer_cuda), dtype=np.float32)
    o,h,l,c = arrays
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = np.log(h/o)*np.log(h/c) + np.log(l/o)*np.log(l/c)
        y = np.sqrt(np.maximum(rs, 0.0)).astype(np.float32)
    bad = ~(np.isfinite(o)&np.isfinite(h)&np.isfinite(l)&np.isfinite(c)&(o>0)&(h>0)&(l>0)&(c>0))
    y[bad] = np.nan
    return y


def rolling_market_residuals(values, market, window: int, min_obs: int, ridge: float = 1e-6) -> np.ndarray:
    x = np.ascontiguousarray(values, dtype=np.float32)
    m = np.ascontiguousarray(market, dtype=np.float32)
    if _n is not None:
        return np.asarray(_n.rolling_market_residuals(x, m, window, min_obs, ridge), dtype=np.float32)
    # Vectorized fallback, ticker-by-ticker to keep memory bounded.
    T,N=x.shape; out=np.full_like(x,np.nan)
    for j in range(N):
        y=x[:,j]; valid=np.isfinite(y)&np.isfinite(m)
        cnt=np.r_[0,np.cumsum(valid)]
        sm=np.r_[0,np.cumsum(np.where(valid,m,0.0),dtype=np.float64)]
        sy=np.r_[0,np.cumsum(np.where(valid,y,0.0),dtype=np.float64)]
        smm=np.r_[0,np.cumsum(np.where(valid,m*m,0.0),dtype=np.float64)]
        smy=np.r_[0,np.cumsum(np.where(valid,m*y,0.0),dtype=np.float64)]
        for t in range(T):
            if not valid[t]: continue
            lo=max(0,t-window); hi=t; n=cnt[hi]-cnt[lo]
            if n<min_obs: continue
            a=sm[hi]-sm[lo]; b=sy[hi]-sy[lo]; aa=smm[hi]-smm[lo]; ab=smy[hi]-smy[lo]
            mm=a/n; my=b/n; var=max(aa-a*a/n,0.0); cov=ab-a*b/n
            beta=cov/(var+ridge*n); alpha=my-beta*mm
            out[t,j]=y[t]-(alpha+beta*m[t])
    return out


def rolling_standardize(values, window: int, min_obs: int, clip: float = 8.0, eps: float = 1e-6) -> np.ndarray:
    x=np.ascontiguousarray(values,dtype=np.float32)
    if _n is not None:
        return np.asarray(_n.rolling_standardize(x, window, min_obs, clip, eps), dtype=np.float32)
    import pandas as pd
    df=pd.DataFrame(x)
    mu=df.rolling(window,min_periods=min_obs).mean().shift(1)
    sd=df.rolling(window,min_periods=min_obs).std(ddof=1).shift(1)
    return np.clip(((df-mu)/(sd+eps)).to_numpy(np.float32),-clip,clip)


def ridge_operator(X, Y, ridge_lambda: float, prefer_cuda: bool = True) -> np.ndarray:
    X=np.ascontiguousarray(X,dtype=np.float32); Y=np.ascontiguousarray(Y,dtype=np.float32)
    if X.ndim!=2 or Y.shape!=X.shape: raise ValueError("X and Y must have identical W x N shapes")
    info=backend_info()
    if prefer_cuda and _n is not None and info.get("cuda_available",False):
        return np.asarray(_n.ridge_operator(X,Y,float(ridge_lambda)),dtype=np.float32)
    # CPU fallback. Coefficient C solves Y = X C; propagation operator is A=C^T.
    G=X.T@X
    G.flat[::G.shape[0]+1]+=np.float32(ridge_lambda)
    R=X.T@Y
    C=np.linalg.solve(G.astype(np.float64),R.astype(np.float64))
    return np.asarray(C.T,dtype=np.float32)


def frobenius_distance(A,B) -> float:
    a=np.ascontiguousarray(A,dtype=np.float32); b=np.ascontiguousarray(B,dtype=np.float32)
    if _n is not None: return float(_n.frobenius_distance(a,b))
    return float(np.linalg.norm(a-b))
