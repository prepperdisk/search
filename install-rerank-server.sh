#!/bin/sh
# Installs the Prepper Disk reranking service on the Pi.
#
#   sudo ./install-rerank-server.sh /path/to/search-folder
#
# The search folder is the one that holds prepper-disk-search.html and the
# models/ folder (the folder nginx serves as /home/search/). Safe to re-run:
# it updates the service in place.
set -e

SEARCH_DIR="$1"
HERE="$(cd "$(dirname "$0")" && pwd)"
APP=/opt/prepper-rerank
MODEL_SRC="$SEARCH_DIR/models/Xenova/ms-marco-MiniLM-L-6-v2"
NGINX_SNIPPET=/etc/nginx/conf.d/prepper-rerank.conf

fail() { echo "ERROR: $*" >&2; exit 1; }

[ "$(id -u)" = 0 ] || fail "run with sudo"
[ -n "$SEARCH_DIR" ] || fail "usage: sudo $0 /path/to/search-folder"
[ -f "$MODEL_SRC/onnx/model_quantized.onnx" ] && [ -f "$MODEL_SRC/tokenizer.json" ] \
  || fail "model not found in $MODEL_SRC (run get-model.sh in the search folder first)"

case "$(uname -m)" in
  aarch64|x86_64) ;;
  *) fail "this needs a 64-bit OS (found $(uname -m)); onnxruntime has no 32-bit ARM build" ;;
esac

echo "1/5 Python environment"
command -v python3 >/dev/null || fail "python3 not found"
python3 -c 'import venv' 2>/dev/null || apt-get install -y python3-venv
mkdir -p "$APP"
[ -x "$APP/venv/bin/python" ] || python3 -m venv "$APP/venv"
"$APP/venv/bin/pip" install --quiet --upgrade pip
"$APP/venv/bin/pip" install --quiet "onnxruntime>=1.17" numpy

echo "2/5 Service files and model"
install -m 0644 "$HERE/rerank_server.py" "$APP/rerank_server.py"
mkdir -p "$APP/model/onnx"
install -m 0644 "$MODEL_SRC/tokenizer.json" "$APP/model/tokenizer.json"
install -m 0644 "$MODEL_SRC/onnx/model_quantized.onnx" "$APP/model/onnx/model_quantized.onnx"

echo "3/5 systemd service"
cat > /etc/systemd/system/prepper-rerank.service <<EOF
[Unit]
Description=Prepper Disk search reranking
After=network.target

[Service]
Environment=RERANK_MODEL_DIR=$APP/model
Environment=RERANK_PORT=8899
Environment=RERANK_THREADS=3
Environment=RERANK_BUSY_WAIT=3
ExecStart=$APP/venv/bin/python $APP/rerank_server.py
Restart=on-failure
RestartSec=5
DynamicUser=yes
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes
NoNewPrivileges=yes
Nice=5
MemoryMax=400M

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --quiet prepper-rerank
systemctl restart prepper-rerank

echo "4/5 waiting for the model to load"
i=0
until curl -fsS http://127.0.0.1:8899/rerank/health >/dev/null 2>&1; do
  i=$((i + 1))
  [ $i -le 60 ] || { journalctl -u prepper-rerank -n 20 --no-pager; fail "service did not start"; }
  sleep 1
done

echo "5/5 nginx route /rerank/"
cat > "$NGINX_SNIPPET" <<'EOF'
# Prepper Disk search reranking (installed by install-rerank-server.sh)
location /rerank/ {
    proxy_pass http://127.0.0.1:8899;
    proxy_read_timeout 30s;
    client_max_body_size 128k;
}
EOF
if nginx -t >/dev/null 2>&1; then
  systemctl reload nginx
else
  # conf.d is read outside the server block on this nginx: a location can't go there.
  rm -f "$NGINX_SNIPPET"
  echo
  echo "Could not add the route automatically. Add this inside your server { } block, then reload nginx:"
  echo
  echo "    location /rerank/ {"
  echo "        proxy_pass http://127.0.0.1:8899;"
  echo "        proxy_read_timeout 30s;"
  echo "        client_max_body_size 128k;"
  echo "    }"
  echo
fi

echo
echo "Done. Test it with:"
echo "  curl -s http://127.0.0.1/rerank/health"
echo "  curl -s -X POST -H 'Content-Type: application/json' \\"
echo "       -d '{\"question\":\"how to purify water\",\"passages\":[\"Boil water for one minute to kill germs.\",\"The album was released in 2004.\"]}' \\"
echo "       http://127.0.0.1/rerank/score"
