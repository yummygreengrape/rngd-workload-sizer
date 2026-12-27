#!/usr/bin/env bash
# 평가 서버의 모든 측정 산출물을 로컬 저장소로 회수한다.
# rsync 가 서버에 없어 tar 파이프를 쓴다.
#
# 회수 대상
#   data/raw/{run_id}/     요청별 JSONL · metrics 시계열 · meta · summary
#   data/server_logs/serve/    furiosa-llm serve 의 stdout/stderr (설정별)
#   data/server_logs/runs/     벤치마크 실행 stdout (조건별 진행 로그)
#   data/server_logs/configs/  실행에 쓰인 config (동적 생성분 포함 — 실험 정의 그 자체)
#   data/server_logs/system/   furiosa-smi 스냅샷, 커널·패키지 정보
#
# 사용법: benchmark/sync_results.sh <ssh 별칭>   (또는 RNGD_SSH_HOST=<ssh 별칭>)
# 서버 이름은 공개 저장소에 남기지 않는다. 기본값을 두지 않고, 스냅샷의 uname 에서도 뺀다.
set -euo pipefail
HOST="${1:-${RNGD_SSH_HOST:-}}"
if [ -z "$HOST" ]; then
  echo "사용법: $0 <ssh 별칭>  (또는 RNGD_SSH_HOST 환경 변수)" >&2
  exit 2
fi
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAMP="$(date +%Y%m%d-%H%M%S)"
LABEL="rngd-eval"
# 받기 전에 실제 이름을 알아 둔다. 알아내지 못하면 지울 수도 없으므로 받지 않는다.
REMOTE_NAME="$(ssh -o BatchMode=yes "$HOST" 'uname -n')"
if [ -z "$REMOTE_NAME" ]; then
  echo "서버 이름을 확인하지 못해 회수하지 않습니다." >&2
  exit 1
fi
# 임시 폴더에 받아 이름을 지운 뒤에만 data/ 로 옮긴다. 도중에 끊기면 data/ 는 그대로다.
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/data/server_logs"/{serve,runs,configs,system}

echo "[1/5] 측정 결과 (data/raw)"
ssh -o BatchMode=yes "$HOST" 'cd /root/rngd-bench && tar czf - data/raw' | tar xzf - -C "$STAGE"

echo "[2/5] 서버 기동 로그"
ssh -o BatchMode=yes "$HOST" 'cd /root/bench_logs && tar czf - . 2>/dev/null' \
  | tar xzf - -C "$STAGE/data/server_logs/serve"

echo "[3/5] 벤치마크 실행 로그"
ssh -o BatchMode=yes "$HOST" 'cd /root/rngd-bench/logs && tar czf - . 2>/dev/null' \
  | tar xzf - -C "$STAGE/data/server_logs/runs"

echo "[4/5] 실행에 쓰인 config (동적 생성분 포함)"
ssh -o BatchMode=yes "$HOST" 'cd /tmp && tar czf - $(ls c1_*.json c2_*.json 2>/dev/null) 2>/dev/null || true' \
  | tar xzf - -C "$STAGE/data/server_logs/configs" 2>/dev/null || true
ssh -o BatchMode=yes "$HOST" 'cd /root/rngd-bench && tar czf - benchmark/configs' \
  | tar xzf - -C "$STAGE/data/server_logs/configs" --strip-components=1

echo "[5/5] 시스템 스냅샷"
# 2>&1 은 서버 쪽에만 건다. ssh 자신의 오류문에는 접속 별칭이 나온다.
ssh -o BatchMode=yes "$HOST" '
  exec 2>&1
  echo "### date"; date -u; echo
  echo "### furiosa-smi info"; furiosa-smi info; echo
  echo "### furiosa-smi status"; furiosa-smi status 2>&1 | head -40; echo
  echo "### furiosa-smi ps"; furiosa-smi ps; echo
  echo "### furiosa-smi topo"; furiosa-smi topo; echo
  echo "### furiosa-smi version"; furiosa-smi version; echo
  echo "### uname"; uname -srvmo; echo
  echo "### pip (furiosa/torch/transformers)"; pip3 list 2>/dev/null | grep -iE "furiosa|torch|transformers|numpy"; echo
  echo "### free"; free -g; echo
  echo "### loadavg"; cat /proc/loadavg
' > "$STAGE/data/server_logs/system/snapshot-$STAMP.txt"

# 서버에 남은 원본(meta.json 등)에는 실제 이름이 있어, 받을 때마다 바꾼다.
# 전체 이름과 도메인을 뗀 짧은 이름을 대소문자 구분 없이 찾는다. 색상 코드(ESC[32m)와 JSON 이스케이프(\n)
# 바로 뒤의 이름도 바꾼다. 다른 글자에 붙어 바꾸지 못한 이름이 남으면 data/ 로 옮기지 않고 멈춘다.
echo "[정리] 실제 서버 이름을 $LABEL 로 변경"
find "$STAGE/data" -type f -print0 | STAGE="$STAGE" REMOTE_NAME="$REMOTE_NAME" LABEL="$LABEL" perl -0ne '
  BEGIN {
    my $full = $ENV{REMOTE_NAME};
    (my $short = $full) =~ s/\..*//s;
    my @names = grep { length && lc($_) ne "localhost" && lc($_) ne lc($ENV{LABEL}) } ($full, $short);
    $any = @names ? join("|", map { quotemeta } @names) : "(?!)";
    $any = qr/$any/i;
    $before = qr/(?:\e|\\u001b)\[[0-9;]*m|\\[nrtbf]|(?<![A-Za-z0-9-])/i;
    $label = quotemeta $ENV{LABEL};
    @left = ();
  }
  chomp(my $f = $_);
  my $rel = substr($f, length($ENV{STAGE}) + 1);
  if ($rel =~ $any) { push @left, "$rel (파일 이름)"; next }
  open(my $in, "<:raw", $f) or die "읽지 못함: $rel: $!\n";
  my $body = do { local $/; <$in> }; close $in;
  next unless defined $body;
  if ($body =~ s/($before)$any(?![A-Za-z0-9-])/$1$ENV{LABEL}/g) {
    chmod 0644, $f;
    open(my $out, ">:raw", $f) or die "쓰지 못함: $rel: $!\n";
    print $out $body; close $out or die "쓰지 못함: $rel: $!\n";
  }
  (my $rest = $body) =~ s/$label//g;
  push @left, $rel if $rest =~ $any;
  END {
    if (@left) {
      print STDERR "실제 서버 이름으로 보이는 글자가 남아 data/ 로 옮기지 않았습니다:\n", map { "  $_\n" } @left;
      $? = 1;
    }
  }
'
mkdir -p "$REPO/data"
cp -Rp "$STAGE/data/." "$REPO/data/"

echo "완료"
find "$REPO/data" -type f | wc -l | xargs echo "  파일 수:"
du -sh "$REPO/data"
