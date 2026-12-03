# release_v2

`fold_assignment.parquet`에 `component_id`를 추가했다. 컬럼은 `sha256, group_id, component_id, split, fold`다.

- 146,235행. 행 순서·자료형·기존 네 컬럼의 모든 값은 v1과 동일하다. 분할을 다시 실행하지 않았다.
- `component_id`는 v1 생성에 사용한 중복 CSV, 격리 해시와 Union 로직을 이용해 복원한 `union.find(group_id)` 결과다. JSON 문자열 형식의 성분 대표 패키지 키를 그대로 저장했다. 별칭이 없는 그룹은 group_id와 같다.
- 고유 group_id는 109,801개, 고유 component_id는 109,794개다. 현재 남은 행에서 둘 이상의 group_id를 포함하는 성분은 7개다. component_id와 group_id가 다른 행은 9행이다. 일부 대표 패키지명은 중복 CSV에만 존재할 수 있다.
- 부트스트랩의 재표집 단위와 서브그룹 교차검증의 groups에는 **component_id**를 사용한다. group_id는 패키지명 수준 식별·보고에 사용한다. component_id는 학습 피처에 넣지 않는다.
- split/fold, 기존 컬럼 전체의 정확한 일치, 저장 후 재로딩 검증, component_id 누락 여부, dev/test 성분 교집합 0건 및 개발 성분별 단일 fold를 검사해 통과했다.
- v1 폴더의 모든 파일은 작업 전후 SHA-256이 동일하다. `validation_log.json`에 비교 결과와 해시를 기록했다.
- 정상/악성 건수 CSV와 출처를 포함한 격리 CSV는 v1에서 그대로 복사했다. 비율과 격리 정책은 변경하지 않았다.

재현 스크립트는 상위 폴더의 `upgrade_release_v2.py`다. `create_folds.py`의 신규 생성 결과에도 component_id가 포함되도록 반영했고, 누수 검출 테스트 7개를 통과했다.

```python
import pandas as pd
folds = pd.read_parquet('fold_assignment.parquet')
# 그룹 부트스트랩: component_id를 복원추출한 뒤 선택된 성분의 행 전체를 사용한다.
# 서브그룹 CV: groups=dev['component_id']
```
