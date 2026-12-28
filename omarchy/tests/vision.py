"""Run against a local nanollama Glimmer 1.5 or Gemma 4 26B server with its sibling projector."""
import base64
import json
import struct
import sys
import urllib.error
import urllib.request
import zlib


def png(color, inside):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    size = 384
    rows = bytearray()
    for y in range(-192, 192):
        rows.append(0)
        for x in range(-192, 192):
            rows.extend(color if inside(x, y) else (255, 255, 255))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def ask(data, stream=False):
    url = "data:image/png;base64," + base64.b64encode(data).decode()
    parts = [{"type": "image_url", "image_url": {"url": url}},
             {"type": "text", "text": "What color is the shape and what shape is it? Answer with two words."}]
    body = {"temperature": 0, "reasoning_effort": "none", "max_tokens": 24,
            "messages": [{"role": "user", "content": parts}]}
    if stream:
        body.update(stream=True, stream_options={"include_usage": True})
    endpoint = f"http://127.0.0.1:{int(sys.argv[1])}/v1/chat/completions"
    req = urllib.request.Request(endpoint, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as res:
        if stream:
            events = [line[6:].strip() for line in res if line.startswith(b"data: ")]
            assert events.pop() == b"[DONE]"
            chunks = [json.loads(event) for event in events]
            assert chunks[-1]["usage"]["image_tokens"] > 0
            return "".join(choice["delta"].get("content") or ""
                           for chunk in chunks for choice in chunk["choices"]).strip().lower()
        result = json.load(res)
        assert result["usage"]["image_tokens"] > 0
        return result["choices"][0]["message"]["content"].strip().lower()


if __name__ == "__main__":
    for expected, rgb, shape in [
        ("red circle", (255, 0, 0), lambda x, y: x*x + y*y < 144**2),
        ("blue triangle", (0, 0, 255), lambda x, y: 2*abs(x) < y+154 and y < 145),
        ("green square", (0, 128, 0), lambda x, y: max(abs(x), abs(y)) < 144),
    ]:
        actual = ask(png(rgb, shape), stream=expected == "blue triangle")
        print(expected, "->", actual, flush=True)
        assert expected in actual
    try:
        ask(b"invalid")
    except urllib.error.HTTPError as exc:
        assert exc.code == 400
    else:
        raise AssertionError("bad image accepted")
