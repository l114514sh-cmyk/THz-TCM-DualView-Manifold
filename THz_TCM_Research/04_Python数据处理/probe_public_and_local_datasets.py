import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json
import re
import ssl
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_ROOT = PROJECT_DIR / "01_原始实验数据"
OUT_PILOT_DIR = PROJECT_DIR / "05_实验结果" / "V3_Pilot"
EXT_PUBLIC_DIR = DATA_ROOT / "External_Public_THz"
OUT_PILOT_DIR.mkdir(parents=True, exist_ok=True)
EXT_PUBLIC_DIR.mkdir(parents=True, exist_ok=True)

PRIMARY_FOLDERS = {
    "Astragali_Radix": DATA_ROOT / "黄芪",
    "Ziziphi_Spinosae_Semen": DATA_ROOT / "酸枣仁",
    "Gastrodia_elata": DATA_ROOT / "天麻",
}
UNUSED_FOLDER = DATA_ROOT / "新建文件夹"
GINSENG_V2_DIR = DATA_ROOT / "External_Ginseng_Mendeley" / "Dataset"

HEADERS_HTTP = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Python-URLLib/3.12 THz-Research-Probe"
}


def md5_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def http_get_json(url: str, timeout: int = 60):
    req = urllib.request.Request(url, headers={**HEADERS_HTTP, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace")), resp.geturl()


def http_get_text(url: str, timeout: int = 60):
    req = urllib.request.Request(url, headers=HEADERS_HTTP)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace"), resp.geturl()


def download_file(url: str, dest: Path, timeout: int = 60, max_bytes: int = 150 * 1024 * 1024):
    if dest.exists() and dest.stat().st_size > 0:
        return {"status": "cached", "bytes": dest.stat().st_size, "path": str(dest)}
    req = urllib.request.Request(url, headers=HEADERS_HTTP)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        cl = resp.headers.get("Content-Length")
        if cl and int(cl) > max_bytes:
            return {"status": "skipped_too_large", "content_length": int(cl)}
        dest.parent.mkdir(parents=True, exist_ok=True)
        total = 0
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as f:
            while True:
                buf = resp.read(256 * 1024)
                if not buf:
                    break
                total += len(buf)
                if total > max_bytes:
                    tmp.unlink(missing_ok=True)
                    return {"status": "skipped_too_large_stream", "bytes_read": total}
                f.write(buf)
        tmp.replace(dest)
    return {"status": "downloaded", "bytes": dest.stat().st_size, "path": str(dest)}


def _parabolic_peak_time(t_ps, sig):
    idx = int(np.argmax(np.abs(sig)))
    if 0 < idx < len(sig) - 1:
        y0, y1, y2 = abs(sig[idx - 1]), abs(sig[idx]), abs(sig[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-18:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
            return float(t_ps[idx] + delta * (t_ps[idx + 1] - t_ps[idx]))
    return float(t_ps[idx])


def audit_local_unused():
    print("=" * 88)
    print("[1/3] Auditing local unused 2026-05-21 files & MD5 deduplication")
    print("=" * 88)
    sz_cache = np.load(DATA_ROOT / "酸枣仁" / "suanzaoren_fast_cache.npz", allow_pickle=True)
    target_freq = sz_cache["freq"].astype(np.float64)

    primary_hashes = {}
    for mat_k, folder in PRIMARY_FOLDERS.items():
        for xf in sorted(folder.glob("*.xlsx")):
            primary_hashes[md5_file(xf)] = f"{mat_k}/{xf.name}"

    # Check 2026-06-07 Suanzaoren reference power at ~0.5 THz for baseline drift comparison
    sz_ref_pow_05 = []
    for xf in sorted((DATA_ROOT / "酸枣仁").glob("*.xlsx")):
        wb = openpyxl.load_workbook(xf, read_only=True, data_only=True)
        if "功率" in wb.sheetnames:
            rows = list(wb["功率"].iter_rows(values_only=True))
            arr = np.array([[float(x) if x is not None else np.nan for x in r] for r in rows[1:]], dtype=np.float64)
            idx05 = int(np.argmin(np.abs(arr[:, 0] - 0.5)))
            sz_ref_pow_05.append(float(arr[idx05, 1]))
        wb.close()
    sz_ref_median_05 = float(np.median(sz_ref_pow_05)) if sz_ref_pow_05 else np.nan

    unused_files = sorted(UNUSED_FOLDER.rglob("*.xlsx"))
    dedup_report = []
    seen_unused_hashes = {}
    unique_probes = []

    for xf in unused_files:
        h = md5_file(xf)
        rel = str(xf.relative_to(DATA_ROOT))
        if h in primary_hashes:
            dedup_report.append({"file": rel, "md5": h, "status": "duplicate_of_primary", "match": primary_hashes[h]})
            continue
        if h in seen_unused_hashes:
            dedup_report.append({"file": rel, "md5": h, "status": "duplicate_within_unused", "match": seen_unused_hashes[h]})
            continue
        seen_unused_hashes[h] = rel
        dedup_report.append({"file": rel, "md5": h, "status": "unique_unused"})
        unique_probes.append(xf)

    print(f"Primary files hashed: {len(primary_hashes)} | Unused scanned: {len(unused_files)} | Unique unused: {len(unique_probes)}")
    for d in dedup_report:
        if d["status"] == "unique_unused":
            print(f"  [UNIQUE] {d['file']} (md5={d['md5'][:10]})")

    npz_payload = {"freq": target_freq, "sz_0607_ref_pow_05_median": np.array([sz_ref_median_05])}
    probe_details = []

    for idx, xf in enumerate(unique_probes):
        wb = openpyxl.load_workbook(xf, read_only=True, data_only=True)
        sheets = wb.sheetnames

        def read_sheet_arr(sname):
            ws = wb[sname]
            ws.reset_dimensions()
            rows = list(ws.iter_rows(values_only=True))
            hdr = [str(c) for c in rows[0]]
            arr = np.array([[float(x) if x is not None else np.nan for x in r] for r in rows[1:]], dtype=np.float64)
            return hdr, arr

        hdr_a, arr_a = read_sheet_arr("吸收系数")
        hdr_n, arr_n = read_sheet_arr("折射率")
        hdr_t, arr_t = read_sheet_arr("时域") if "时域" in sheets else ([], None)
        hdr_p, arr_p = read_sheet_arr("功率") if "功率" in sheets else ([], None)
        wb.close()

        fa = arr_a[:, 0]
        fn = arr_n[:, 0]
        fmask = (fa >= target_freq[0] - 1e-4) & (fa <= target_freq[-1] + 1e-4)
        freq_sub = fa[fmask]
        aligned = len(freq_sub) == len(target_freq) and float(np.max(np.abs(freq_sub - target_freq))) < 1e-3

        ra = arr_a[fmask, 1:].T.astype(np.float64)  # (n_scans, n_freq)
        fmask_n = (fn >= target_freq[0] - 1e-4) & (fn <= target_freq[-1] + 1e-4)
        rr = arr_n[fmask_n, 1:].T.astype(np.float64)

        n_means = np.nanmean(rr, axis=1)
        a_means = np.nanmean(ra, axis=1)
        qc_ok = (n_means >= 1.2) & (n_means <= 2.6) & (a_means <= 55.0) & np.all(np.isfinite(ra), axis=1) & np.all(np.isfinite(rr), axis=1)

        ref_pow_05 = np.nan
        if arr_p is not None:
            i05 = int(np.argmin(np.abs(arr_p[:, 0] - 0.5)))
            ref_pow_05 = float(arr_p[i05, 1])

        dt_ps = np.array([], dtype=np.float64)
        if arr_t is not None and arr_t.shape[1] >= 3:
            t_ps = arr_t[:, 0]
            tp_ref = _parabolic_peak_time(t_ps, arr_t[:, 1])
            dt_ps = np.array([_parabolic_peak_time(t_ps, arr_t[:, c]) - tp_ref for c in range(2, arr_t.shape[1])], dtype=np.float64)

        # Clean key identifier
        stem = xf.stem
        key = f"u{idx}"
        npz_payload[f"{key}__ra"] = ra
        npz_payload[f"{key}__rr"] = rr
        npz_payload[f"{key}__qc_ok"] = qc_ok
        npz_payload[f"{key}__dt_p"] = dt_ps
        npz_payload[f"{key}__headers"] = np.array(hdr_a[1:], dtype=object)

        rec = {
            "key": key,
            "file": str(xf.relative_to(DATA_ROOT)),
            "stem": stem,
            "sheets": sheets,
            "n_scans_raw": int(ra.shape[0]),
            "n_scans_qc_pass": int(np.sum(qc_ok)),
            "n_freq_pts_in_window": int(ra.shape[1]),
            "aligned_with_022_104_358pt": bool(aligned),
            "n_mean_median": round(float(np.nanmedian(n_means)), 4),
            "n_mean_range": [round(float(np.nanmin(n_means)), 4), round(float(np.nanmax(n_means)), 4)],
            "a_mean_median": round(float(np.nanmedian(a_means)), 2),
            "a_mean_range": [round(float(np.nanmin(a_means)), 2), round(float(np.nanmax(a_means)), 2)],
            "ref_pow_05thz": round(float(ref_pow_05), 4) if np.isfinite(ref_pow_05) else None,
            "ref_pow_shift_vs_0607": round(float(ref_pow_05 - sz_ref_median_05), 4) if np.isfinite(ref_pow_05) and np.isfinite(sz_ref_median_05) else None,
            "dt_p_median_ps": round(float(np.nanmedian(dt_ps)), 4) if len(dt_ps) else None,
            "dt_p_range_ps": [round(float(np.nanmin(dt_ps)), 4), round(float(np.nanmax(dt_ps)), 4)] if len(dt_ps) else None,
            "sample_headers_first5": hdr_a[1:6],
        }
        probe_details.append(rec)
        print(
            f"  [{key}] {stem}: raw={rec['n_scans_raw']}, qc={rec['n_scans_qc_pass']}, "
            f"aligned={aligned}, n_med={rec['n_mean_median']}, a_med={rec['a_mean_median']}, "
            f"ref_shift={rec['ref_pow_shift_vs_0607']}"
        )

    np.savez_compressed(OUT_PILOT_DIR / "local_unused_20260521_probe.npz", **npz_payload)
    return {
        "primary_count": len(primary_hashes),
        "unused_scanned": len(unused_files),
        "dedup_report": dedup_report,
        "unique_probes": probe_details,
        "sz_0607_ref_pow_05_median": sz_ref_median_05,
    }


def audit_local_ginseng_v2():
    print("\n" + "=" * 88)
    print("[2/3] Auditing local Mendeley V2 Ginseng (G1..G6, 42 tablets)")
    print("=" * 88)
    parts = []
    freq_grid = None
    for j in range(1, 7):
        da = pd.read_csv(GINSENG_V2_DIR / f"data_a{j}.csv")
        dn = pd.read_csv(GINSENG_V2_DIR / f"data_n{j}.csv")
        lbl = pd.read_csv(GINSENG_V2_DIR / f"label_{j}.csv", header=None).values.ravel().astype(int)
        if freq_grid is None:
            freq_grid = da.iloc[:, 0].values.astype(float)
        ra = da.iloc[:, 1:].values.T.astype(float)
        rr = dn.iloc[:, 1:].values.T.astype(float)
        a_mean = ra.mean(axis=1)
        n_mean = rr.mean(axis=1)
        rec = {
            "partition": f"G{j}",
            "n_samples": int(len(lbl)),
            "class0": int(np.sum(lbl == 0)),
            "class1": int(np.sum(lbl == 1)),
            "a_mean_cls0": round(float(a_mean[lbl == 0].mean()), 3) if np.any(lbl == 0) else None,
            "a_mean_cls1": round(float(a_mean[lbl == 1].mean()), 3) if np.any(lbl == 1) else None,
            "n_mean_cls0": round(float(n_mean[lbl == 0].mean()), 4) if np.any(lbl == 0) else None,
            "n_mean_cls1": round(float(n_mean[lbl == 1].mean()), 4) if np.any(lbl == 1) else None,
            "a_part_mean": round(float(a_mean.mean()), 3),
            "n_part_mean": round(float(n_mean.mean()), 4),
        }
        parts.append(rec)
        print(
            f"  {rec['partition']}: n={rec['n_samples']} (c0={rec['class0']}, c1={rec['class1']}) | "
            f"a_mean(c0={rec['a_mean_cls0']}, c1={rec['a_mean_cls1']}) | "
            f"n_mean(c0={rec['n_mean_cls0']}, c1={rec['n_mean_cls1']})"
        )
    return {
        "n_freq": int(len(freq_grid)),
        "freq_range_thz": [float(freq_grid.min()), float(freq_grid.max())],
        "partitions": parts,
    }


def probe_zenodo_luo2026():
    print("\n--- [Public 1] Zenodo Luo 2026 Cold-Pressed Polymers (10.5281/zenodo.23941281) ---")
    out_dir = EXT_PUBLIC_DIR / "Zenodo_Luo2026_Polymers"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"doi": "10.5281/zenodo.23941281", "dir": str(out_dir)}
    try:
        meta, _ = http_get_json("https://zenodo.org/api/records/23941281")
        res["title"] = meta.get("metadata", {}).get("title")
        files = meta.get("files", [])
        res["api_files"] = [{"key": f.get("key"), "size": f.get("size")} for f in files]
        downloads = []
        for f in files:
            key = f.get("key")
            dl_url = f.get("links", {}).get("self")
            if dl_url and key:
                dres = download_file(dl_url, out_dir / key)
                downloads.append({"file": key, **dres})
                if key.endswith(".zip") and dres.get("status") in ("downloaded", "cached"):
                    with zipfile.ZipFile(out_dir / key) as zf:
                        zf.extractall(out_dir / "extracted")
                        res["zip_contents"] = zf.namelist()[:60]
        res["downloads"] = downloads
        ext = out_dir / "extracted"
        if ext.exists():
            all_ext = sorted([str(p.relative_to(ext)) for p in ext.rglob("*") if p.is_file()])
            res["extracted_files_count"] = len(all_ext)
            res["extracted_files_sample"] = all_ext[:40]
            # Inspect CSV/MAT/XLSX/PY schemas
            schemas = {}
            for p in ext.rglob("*"):
                if not p.is_file():
                    continue
                if p.suffix.lower() == ".csv" and len(schemas) < 10:
                    try:
                        df = pd.read_csv(p, nrows=5)
                        schemas[str(p.relative_to(ext))] = {
                            "shape_head": list(df.shape),
                            "cols_first12": [str(c) for c in df.columns[:12]],
                            "full_rows_est": sum(1 for _ in p.open("r", encoding="utf-8", errors="ignore")) - 1,
                        }
                    except Exception as e:
                        schemas[str(p.relative_to(ext))] = {"err": str(e)}
            res["csv_schemas"] = schemas
        res["status"] = "ok"
        print(f"  OK: {res.get('title')} | extracted={res.get('extracted_files_count', 0)}")
    except Exception as e:
        res["status"] = "error"
        res["error"] = repr(e)
        print(f"  ERR: {e}")
    return res


def probe_rdg_kidney_stones():
    print("\n--- [Public 2] RDG Kidney Stones (10.57745/4yv9zz) ---")
    out_dir = EXT_PUBLIC_DIR / "RDG_KidneyStones"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"doi": "10.57745/4yv9zz", "dir": str(out_dir)}
    try:
        meta, final_url = http_get_json(
            "https://entrepot.recherche.data.gouv.fr/api/datasets/:persistentId/?persistentId=doi:10.57745/4yv9zz"
        )
        res["resolved_url"] = final_url
        latest = meta.get("data", {}).get("latestVersion", {})
        files = latest.get("files", [])
        res["api_files"] = []
        downloads = []
        for f in files:
            df = f.get("dataFile", {})
            fid = df.get("id")
            fname = df.get("filename")
            fsize = df.get("filesize", 0)
            res["api_files"].append({"id": fid, "filename": fname, "size": fsize, "contentType": df.get("contentType")})
            if fid and fname:
                dl_url = f"https://entrepot.recherche.data.gouv.fr/api/access/datafile/{fid}"
                dres = download_file(dl_url, out_dir / fname)
                downloads.append({"file": fname, **dres})
                if fname.lower().endswith(".zip") and dres.get("status") in ("downloaded", "cached"):
                    with zipfile.ZipFile(out_dir / fname) as zf:
                        zf.extractall(out_dir / "extracted")
                        res["zip_contents"] = zf.namelist()[:40]
        res["downloads"] = downloads
        schemas = {}
        for p in sorted(out_dir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in (".csv", ".tsv", ".txt", ".xlsx", ".json"):
                continue
            rel = str(p.relative_to(out_dir))
            try:
                if p.suffix.lower() in (".csv", ".tsv"):
                    sep = "\t" if p.suffix.lower() == ".tsv" else ","
                    df = pd.read_csv(p, sep=sep, nrows=5)
                    schemas[rel] = {"cols_first12": [str(c) for c in df.columns[:12]], "ncols": df.shape[1]}
                elif p.suffix.lower() == ".xlsx":
                    xl = pd.ExcelFile(p)
                    schemas[rel] = {"sheets": xl.sheet_names}
            except Exception as e:
                schemas[rel] = {"err": str(e)}
        res["schemas"] = schemas
        res["status"] = "ok"
        print(f"  OK: {len(files)} files found, schemas={list(schemas.keys())[:6]}")
    except Exception as e:
        res["status"] = "error"
        res["error"] = repr(e)
        print(f"  ERR: {e}")
    return res


def probe_strathclyde_polymers():
    print("\n--- [Public 3] Strathclyde Polymer Pellets (10.15129/600b7d06-0cac-4d9e-9b31-409fb82b16ae) ---")
    out_dir = EXT_PUBLIC_DIR / "Strathclyde_Polymers"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"doi": "10.15129/600b7d06-0cac-4d9e-9b31-409fb82b16ae", "dir": str(out_dir)}
    try:
        dc, _ = http_get_json("https://api.datacite.org/dois/10.15129/600b7d06-0cac-4d9e-9b31-409fb82b16ae")
        attrs = dc.get("data", {}).get("attributes", {})
        landing_url = attrs.get("url")
        res["title"] = attrs.get("titles", [{}])[0].get("title")
        res["landing_url"] = landing_url
        if landing_url:
            html, _ = http_get_text(landing_url)
            # Look for Pure file links (/files/... or download links)
            links = sorted(set(re.findall(r'https?://[^\s"\'<>]+/files/[^\s"\'<>]+|/ws/portalfiles/portal/[^\s"\'<>]+', html)))
            abs_links = []
            for lk in links:
                if lk.startswith("/"):
                    abs_links.append("https://pureportal.strath.ac.uk" + lk)
                else:
                    abs_links.append(lk)
            res["discovered_links"] = abs_links[:20]
            downloads = []
            for lk in abs_links[:10]:
                fname = lk.split("/")[-1].split("?")[0] or "download.bin"
                dres = download_file(lk, out_dir / fname, max_bytes=150 * 1024 * 1024)
                downloads.append({"url": lk, **dres})
                if fname.lower().endswith(".zip") and dres.get("status") in ("downloaded", "cached"):
                    with zipfile.ZipFile(out_dir / fname) as zf:
                        zf.extractall(out_dir / "extracted")
                        res["zip_contents_sample"] = zf.namelist()[:40]
                        res["zip_total_files"] = len(zf.namelist())
            res["downloads"] = downloads
        res["status"] = "ok"
        print(f"  OK: {res.get('title')} | links={len(res.get('discovered_links', []))}")
    except Exception as e:
        res["status"] = "error"
        res["error"] = repr(e)
        print(f"  ERR: {e}")
    return res


def probe_mendeley_2026_ginseng():
    print("\n--- [Public 4] Mendeley 2026 Ginseng (10.17632/k4pjjjmgnr) ---")
    out_dir = EXT_PUBLIC_DIR / "Mendeley_Ginseng_2026"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"doi": "10.17632/k4pjjjmgnr", "dir": str(out_dir)}
    try:
        meta, _ = http_get_json("https://data.mendeley.com/public-api/datasets/k4pjjjmgnr")
        res["name"] = meta.get("name")
        res["version"] = meta.get("version")
        files = meta.get("files", [])
        res["api_files"] = [{"filename": f.get("filename"), "size": f.get("size"), "id": f.get("id")} for f in files]
        downloads = []
        for f in files:
            fname = f.get("filename")
            cd = f.get("content_details", {})
            dl_url = cd.get("download_url")
            if fname and dl_url:
                dres = download_file(dl_url, out_dir / fname)
                downloads.append({"file": fname, **dres})
                if fname.lower().endswith(".zip") and dres.get("status") in ("downloaded", "cached"):
                    with zipfile.ZipFile(out_dir / fname) as zf:
                        zf.extractall(out_dir / "extracted")
                        res["zip_contents"] = zf.namelist()[:40]
        res["downloads"] = downloads
        res["status"] = "ok"
        print(f"  OK: {res.get('name')} v{res.get('version')} | files={len(files)}")
    except Exception as e:
        res["status"] = "error"
        res["error"] = repr(e)
        print(f"  ERR: {e}")
    return res


def probe_zenodo_skin():
    print("\n--- [Public 5] Zenodo Skin THz-TDS (10.5281/zenodo.17108141) ---")
    out_dir = EXT_PUBLIC_DIR / "Zenodo_Skin_THz"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"doi": "10.5281/zenodo.17108141", "dir": str(out_dir)}
    try:
        meta, _ = http_get_json("https://zenodo.org/api/records/17108141")
        res["title"] = meta.get("metadata", {}).get("title")
        files = meta.get("files", [])
        res["api_files"] = [{"key": f.get("key"), "size": f.get("size")} for f in files]
        downloads = []
        for f in files:
            key = f.get("key")
            size = f.get("size", 0)
            dl_url = f.get("links", {}).get("self")
            if key and dl_url:
                # Auto-skip >100MB per plan for Skin dataset
                dres = download_file(dl_url, out_dir / key, max_bytes=100 * 1024 * 1024)
                downloads.append({"file": key, "size": size, **dres})
                if key.lower().endswith(".xlsx") and dres.get("status") in ("downloaded", "cached"):
                    xl = pd.ExcelFile(out_dir / key)
                    res["xlsx_sheets"] = {s: list(pd.read_excel(out_dir / key, sheet_name=s, nrows=3).columns[:12]) for s in xl.sheet_names}
        res["downloads"] = downloads
        res["status"] = "ok"
        print(f"  OK: {res.get('title')} | files={[ (f['key'], round(f['size']/1e6, 2)) for f in files ]}")
    except Exception as e:
        res["status"] = "error"
        res["error"] = repr(e)
        print(f"  ERR: {e}")
    return res


def main():
    summary = {
        "local_unused_20260521": audit_local_unused(),
        "local_ginseng_v2": audit_local_ginseng_v2(),
        "public_datasets": {
            "zenodo_luo2026_polymers": probe_zenodo_luo2026(),
            "rdg_kidney_stones": probe_rdg_kidney_stones(),
            "strathclyde_polymers": probe_strathclyde_polymers(),
            "mendeley_2026_ginseng": probe_mendeley_2026_ginseng(),
            "zenodo_skin_thz": probe_zenodo_skin(),
        },
    }
    out_json = OUT_PILOT_DIR / "dataset_probe_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved probe summary ->", out_json)


if __name__ == "__main__":
    main()
