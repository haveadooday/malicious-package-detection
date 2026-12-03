# K6 GuardDog (2026-12-03). 네트워크 없이 빌드(docker build --network none): 미리 받은 wheel 로만 설치. 실행도 --network none.
FROM python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
COPY wheels /wheels
RUN python -m venv /opt/gd && /opt/gd/bin/pip install --no-index --no-cache-dir --find-links /wheels guarddog==3.2.0 && rm -rf /wheels \
 && useradd -m -u 10001 gd
USER gd
WORKDIR /home/gd
ENTRYPOINT ["/opt/gd/bin/guarddog"]
