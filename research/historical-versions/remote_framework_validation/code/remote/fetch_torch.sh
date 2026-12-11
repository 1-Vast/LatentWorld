set -euo pipefail
run=$(cd "$(dirname "$0")" && pwd)
wheel_dir="$run/wheels"
mkdir -p "$wheel_dir"
cd "$wheel_dir"
name='torch-2.5.1+cu121-cp310-cp310-linux_x86_64.whl'
source='https://mirrors.aliyun.com/pytorch-wheels/cu121/torch-2.5.1%2Bcu121-cp310-cp310-linux_x86_64.whl'
size=780429430
chunk=33554432
fetch() {
    local start=$1 part end
    printf -v part 'torch.part.%09d' "$start"
    end=$((start+chunk-1)); ((end < size)) || end=$((size-1))
    curl -fsSL --retry 2 --max-time 200 --range "$start-$end" --output "$part" "$source"
    [[ $(wc -c < "$part") -eq $((end-start+1)) ]]
    printf '%s-%s complete\n' "$start" "$end"
}
export -f fetch
export source size chunk
seq 0 "$chunk" $((size-1)) | xargs -P 16 -n 1 bash -ec 'fetch "$1"' _
cat torch.part.* > "$name"
printf '%s  %s\n' '92af92c569de5da937dd1afb45ecfdd598ec1254cf2e49e3d698cb24d71aae14' "$name" | sha256sum -c
