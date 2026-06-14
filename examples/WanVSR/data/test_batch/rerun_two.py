#!/usr/bin/env python3
"""重跑 video_url.txt 第 15、16 条，打印 TOS 链接与耗时。"""
import json, os, sys, time, urllib.request

BASE = os.environ.get("FLASHVSR_BASE_URL", "http://127.0.0.1:9891").rstrip("/")
URLS = [
    "https://ideaflow.tos-cn-beijing.volces.com/video/vsr/%E9%A3%9E%E4%B9%A620260407-080854.mp4",
    "https://ideaflow.tos-cn-beijing.volces.com/video/vsr/%E9%A3%9E%E4%B9%A620260407-101118.mp4",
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
    for i, url in enumerate(URLS, 15):
        t0 = time.time()
        created = req("POST", "/jobs/from-url", {"video_url": url, "upload_to_tos": True})
        jid = created["job_id"]
        print(f"[{i}] submitted {jid}")
        while True:
            time.sleep(8)
            st = req("GET", f"/jobs/{jid}", timeout=120)
            if st["status"] == "succeeded":
                dur = time.time() - t0
                results.append({
                    "idx": i, "url": url, "job_id": jid,
                    "tos_url": st.get("tos_url"), "duration_seconds": round(dur, 1),
                })
                print(f"[{i}] ok {dur:.1f}s -> {st.get('tos_url')}")
                break
            if st["status"] == "failed":
                print(f"[{i}] FAILED: {st.get('error')}")
                sys.exit(1)
    out = "/mnt/nas/AIGC/project/FlashVSR/examples/WanVSR/data/test_batch/output/rerun_two.json"
    with open(out, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
