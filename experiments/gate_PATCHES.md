# 번들 수정 기록

hook-first v2.1 r2 번들에서 고친 파일을 적는다.
추출기(hook_first_sequences.py, feature/src/archive.py, tokenize_to_ids.py)는 고치지 않았다.

## restage_needed.py (2026-11-22)

- SHA256SUMS 의 원본 해시 : `40991e61d84d962fa79a6abbd8b61fa22e450139650782a9911b49b9002f4bc4`
- 고친 판의 해시         : `aaee7f5037c80684b0537f1def39d12ac1cf4e6dedae7346fa84d615114b16b8`
- 원본 바이트 보존        : `restage_needed.py.orig` (위 원본 해시와 일치 확인)
- `sha256sum -c SHA256SUMS` 에서 `./restage_needed.py: FAILED` 가 난다. 나머지 23개는 OK.

### 이유

DataDog 표본을 다시 묶은 바이트가 데이터셋 해시와 다를 때, 원래 코드는 그 파일을 지웠다.
어긋난 행을 진단하려면 파일을 남기고 실제 해시를 기록해야 했다.

### 바뀐 동작

- `--keep-mismatch` 를 주면 해시가 목록에 없는 파일도 지우지 않는다. 주지 않으면 종전과 같다.
- 출력 폴더에 `restage_map.csv` 를 항상 쓴다.
  컬럼: ecosystem, staged_basename, member, actual_sha256, matched

### diff

```diff
--- restage_needed.py.orig	2026-11-22 14:33:58.391959502 +0900
+++ restage_needed.py	2026-11-22 14:34:35.430252507 +0900
@@ -28,6 +28,8 @@
     parser.add_argument('--datadog-zip', type=Path)
     parser.add_argument('--malregistry-zip', type=Path)
     parser.add_argument('--out', type=Path, required=True)
+    parser.add_argument('--keep-mismatch', action='store_true',
+                        help='keep files whose bytes differ from the dataset row (diagnosis only)')
     args = parser.parse_args()
 
     spec = importlib.util.spec_from_file_location('stage_datasets_original', args.stage_module)
@@ -53,15 +55,20 @@
                'written': 0, 'sha_matches_needed': 0, 'sha_not_in_needed': 0, 'failed': 0, 'name_mismatch': 0,
                'skipped_no_source_zip': 0}
     failures = []
+    mapping = []
 
-    def check(path):
+    def check(path, eco, base, member):
         digest = hashlib.sha256(path.read_bytes()).hexdigest()
         summary['written'] += 1
-        if digest in want_sha:
+        matched = digest in want_sha
+        mapping.append({'ecosystem': eco, 'staged_basename': base, 'member': member,
+                        'actual_sha256': digest, 'matched': 'true' if matched else 'false'})
+        if matched:
             summary['sha_matches_needed'] += 1
         else:
             summary['sha_not_in_needed'] += 1
-            path.unlink()                    # bytes differ from the dataset row: do not keep it
+            if not args.keep_mismatch:
+                path.unlink()                # bytes differ from the dataset row: do not keep it
 
     if jobs['pypi_malregistry.zip']:
         if args.malregistry_zip:
@@ -70,7 +77,7 @@
                     dest = stage.target('malicious', eco, base)
                     try:
                         dest.write_bytes(archive.read(member))
-                        check(dest)
+                        check(dest, eco, base, member)
                     except Exception as exc:
                         summary['failed'] += 1
                         failures.append({'member': member, 'error': type(exc).__name__})
@@ -95,7 +102,7 @@
                             raise ValueError(str(error))
                         if dest.name != base:
                             summary['name_mismatch'] += 1
-                        check(dest)
+                        check(dest, eco, base, member)
                     except Exception as exc:
                         summary['failed'] += 1
                         failures.append({'member': member, 'error': type(exc).__name__ + ': ' + str(exc)[:80]})
@@ -105,6 +112,11 @@
             summary['skipped_no_source_zip'] += len(jobs['datadog'])
 
     args.out.mkdir(parents=True, exist_ok=True)
+    with (args.out / 'restage_map.csv').open('w', encoding='utf-8', newline='') as stream:
+        writer = csv.DictWriter(stream, fieldnames=['ecosystem', 'staged_basename', 'member',
+                                                    'actual_sha256', 'matched'])
+        writer.writeheader()
+        writer.writerows(mapping)
     (args.out / 'restage_summary.json').write_text(json.dumps({**summary, 'failures': failures[:200]}, indent=2),
                                                    encoding='utf-8')
     print(json.dumps(summary, indent=2))
```
