#!/usr/bin/env python3
"""재현 검증 2 (가): 패키지 1개를 묶음(tokenizer_r2)의 tokenize_to_ids._init/_work 로 토큰화한다. 묶음 코드는 고치지 않는다.
부모(tok_run.py)가 자원 제한을 건 자식 프로세스로 띄운다. 결과는 마지막 줄 'RESULT\t<json>' 으로 stdout 에 쓴다.
사용: python -I -B tok_child.py BUNDLE_DIR VOCAB_JSON LENGTH SHA256 ECOSYSTEM ARCHIVE_PATH
"""
import json
import sys

bundle, vocab, length, sha, eco, path = sys.argv[1:7]
sys.path.insert(0, bundle)
import tokenize_to_ids as T  # noqa: E402

T._init(vocab, int(length))
r = T._work({"sha256": sha, "ecosystem": eco, "status": "ok", "archive_path": path})
sys.stdout.write("\nRESULT\t" + json.dumps(r) + "\n")
sys.stdout.flush()
