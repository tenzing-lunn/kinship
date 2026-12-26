#!/bin/bash
# Runs once, as root, when the server first starts. __BUCKET__ and __REGION__ are filled in before it is sent.
set -euxo pipefail
BUCKET=__BUCKET__ REGION=__REGION__
dnf install -y python3.12 python3.12-pip
useradd --system --create-home --home-dir /srv/kinship kinship
cd /srv/kinship
aws s3 cp "s3://$BUCKET/app/" app/ --recursive --only-show-errors
aws s3 cp "s3://$BUCKET/pack/index/" app/data/index/ --recursive --only-show-errors
HUB=.cache/huggingface/hub
aws s3 cp "s3://$BUCKET/pack/resort/" $HUB/models--mixedbread-ai--mxbai-rerank-base-v1/snapshots/800f24c1/ --recursive --only-show-errors
aws s3 cp "s3://$BUCKET/pack/clash/" $HUB/models--MoritzLaurer--DeBERTa-v3-base-mnli-fever-anli/snapshots/6f5cf0a2/ --recursive --only-show-errors
aws s3 cp "s3://$BUCKET/pack/minilm/" .cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx/ --recursive --only-show-errors
python3.12 -m venv venv
venv/bin/pip install -q --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
venv/bin/pip install -q --no-cache-dir -r app/server/requirements.txt
chown -R kinship: /srv/kinship
chmod 700 /srv/kinship

# Fetches the keys and the web address each time Kinship starts. They are never written to the disk (/run is memory).
cat > /usr/local/sbin/kinship-keys <<'K'
#!/bin/bash
umask 077
get() { aws ssm get-parameter --region __REGION__ --name "/kinship/$1" --with-decryption --query Parameter.Value --output text 2>/dev/null; }
{ echo "ANTHROPIC_API_KEY=$(get claude-key)"; echo "KINSHIP_OWNER_KEY=$(get owner-key)"; echo "ADDRESS=$(get address)"; } > /run/kinship.env
K
chmod 700 /usr/local/sbin/kinship-keys

cat > /etc/systemd/system/kinship.service <<'K'
[Unit]
Description=Kinship
After=network-online.target
Wants=network-online.target
[Service]
User=kinship
WorkingDirectory=/srv/kinship/app
Environment=KINSHIP_LISTEN=0.0.0.0 BROWSER=true PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
ExecStartPre=+/usr/local/sbin/kinship-keys
EnvironmentFile=-/run/kinship.env
ExecStart=/srv/kinship/venv/bin/python people.py ${ADDRESS}
Restart=always
RestartSec=10
NoNewPrivileges=yes
ProtectSystem=strict
ReadWritePaths=/srv/kinship
PrivateTmp=yes
[Install]
WantedBy=multi-user.target
K
systemctl daemon-reload
systemctl enable --now kinship
touch /srv/ready
