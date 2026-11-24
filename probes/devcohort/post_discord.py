# Posts a message to the L5-DEV thread via Discord REST (no agent brain needed).
# Usage: python post_discord.py "text"   (reads DISCORD_BOT_TOKEN from ~/.hermes/.env)
import json, os, sys, urllib.request
from pathlib import Path

CHANNEL = "1574601703871873156"

def token():
    env = Path.home() / "AppData/Local/hermes/.env"
    for line in env.read_text(encoding="utf-8").splitlines():
        if line.startswith("DISCORD_BOT_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"')
    raise SystemExit("no DISCORD_BOT_TOKEN")

def main():
    text = sys.argv[1] if len(sys.argv) > 1 else " ".join(sys.stdin)
    tok = token()
    chunks = [text[i:i+1800] for i in range(0, len(text), 1800)] or ["(empty)"]
    for ch in chunks:
        payload = json.dumps({"content": ch,
                              "allowed_mentions": {"parse": []}}).encode()
        req = urllib.request.Request(
            f"https://discord.com/api/v10/channels/{CHANNEL}/messages",
            data=payload, method="POST",
            headers={"Authorization": f"Bot {tok}",
                     "Content-Type": "application/json",
                     "User-Agent": "DiscordBot (https://hermes-agent.nousresearch.com, 1.0)"})
        with urllib.request.urlopen(req, timeout=30) as r:
            msg = json.loads(r.read())
        print(f"posted id={msg.get('id')} len={len(ch)}")

if __name__ == "__main__":
    main()
