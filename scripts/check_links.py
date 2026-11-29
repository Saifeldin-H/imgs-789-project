"""Check that relative Markdown links and images resolve to files in the repository."""
import re, sys, subprocess
from pathlib import Path
from urllib.parse import unquote

root = Path(sys.argv[1]).resolve()
files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "*.md"], cwd=root,
                       capture_output=True, text=True).stdout.split("\n")
# [text](<target>) or [text](target "title")
pat = re.compile(r"!?\[[^\]]*\]\((<[^>]+>|[^)\s]+)(?:\s+\"[^\"]*\")?\)")
fail = total = 0
for rel in filter(None, files):
    p = root / rel
    text = p.read_text(encoding="utf-8")
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    for m in pat.finditer(text):
        t = m.group(1).strip("<>")
        if re.match(r"^[a-z]+:", t) or t.startswith("#"):
            continue
        total += 1
        target = unquote(t.split("#")[0])
        if not (p.parent / target).exists():
            fail += 1
            print(f"BROKEN {rel}: {t}")
print(f"{total} relative links checked, {fail} broken")
sys.exit(1 if fail else 0)
