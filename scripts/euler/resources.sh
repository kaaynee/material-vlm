# Sourced by compare.sh and ladder.sh.
# Resources per model: <number of GPUs> <memory per GPU> <time limit>.
# bf16 weights take about 2 GB per billion parameters, plus room for images and SAM 2.
resources() {
    case $1 in
        qwen2.5-vl-7b)     echo "1 24g 01:00:00" ;;
        qwen3-vl-8b)       echo "1 24g 01:00:00" ;;
        qwen3.5-9b)        echo "1 32g 01:00:00" ;;
        qwen3.5-27b)       echo "1 80g 03:00:00" ;;  # 28B,  ~56 GB
        qwen3-vl-30b-a3b)  echo "1 80g 02:00:00" ;;  # 31B,  ~62 GB, MoE: fast
        qwen3-vl-32b)      echo "1 80g 03:00:00" ;;  # 33B,  ~67 GB
        qwen3.5-35b-a3b)   echo "2 80g 02:00:00" ;;  # 36B,  ~72 GB, MoE: fast
        qwen2.5-vl-72b)    echo "2 80g 04:00:00" ;;  # 73B, ~147 GB
        qwen3.5-122b-a10b) echo "4 80g 04:00:00" ;;  # 125B, ~250 GB
        *) echo "no resources defined for $1 in $0" >&2; return 1 ;;
    esac
}
