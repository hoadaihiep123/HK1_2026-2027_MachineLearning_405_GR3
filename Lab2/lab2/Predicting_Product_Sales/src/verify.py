"""Chạy kiểm tra và ghi log UTF-8, không phụ thuộc encoding PowerShell."""
import subprocess
import sys
from src.config import ROOT


def main():
    result = subprocess.run([sys.executable, '-m', 'pytest', '-q'], cwd=ROOT,
                            capture_output=True, text=True, encoding='utf-8', errors='replace')
    log = result.stdout + result.stderr
    (ROOT/'results/test_results.txt').write_text(log,encoding='utf-8')
    print(log)
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
