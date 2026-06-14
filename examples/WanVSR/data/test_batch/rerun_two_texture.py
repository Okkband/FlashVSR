#!/usr/bin/env python3
"""重跑 compare.html #4 / #13（noise_corr=0.5 后更新 TOS）。"""
import json, os, sys, time, urllib.request

BASE = os.environ.get("FLASHVSR_BASE_URL", "http://127.0.0.1:9891").rstrip("/")
URLS = [
    (4, "https://ideaflow.tos-cn-beijing.volces.com/video/vsr/%E9%A3%9E%E4%B9%A620260610-130116.mp4"),
    (13, "https://ideaflow.tos-cn-beijing.volces.com/video/vsr/%E5%BF%A7%E9%83%81%E7%B4%AB%E6%A8%B1-480p.mp4"),
]


def req(method, path, data=None, timeout=600):
    body = json.dumps(data).encode() if data else None
    headers = {"Accept": "application/json"}
    if body:
        headers["Content-Type"] = "application/json"
    r = urllib.request.Request(f"{BASE}{path}", data=body, headers=headers, method=method)
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def main():
    req("GET", "/healthz", timeout=10)
    results = []
    for idx, url in URLS:
        t0 = time.time()
        created = req("POST", "/jobs/from-url", {"video_url": url, "upload_to_tos": True})
        jid = created["job_id"]
        print(f"[#{idx}] submitted {jid}")
        while True:
            time.sleep(8)
            st = req("GET", f"/jobs/{jid}", timeout=120)
            if st["status"] == "succeeded":
                dur = time.time() - t0
                results.append({
                    "idx": idx, "url": url, "job_id": jid,
                    "tos_url": st.get("tos_url"), "duration_seconds": round(dur, 1),
                })
                print(f"[#{idx}] ok {dur:.1f}s -> {st.get('tos_url')}")
                break
            if st["status"] == "failed":
                print(f"[#{idx}] FAILED: {st.get('error')}")
                sys.exit(1)
    out = os.path.join(os.path.dirname(__file__), "output", "rerun_texture_two.json")
    with open(out, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
