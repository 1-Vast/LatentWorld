# 授权服务器复算

以下命令读取冻结的成对视野、四个不规则日期及外部测量。完整读出、时间核与模型留在已授权服务器。历史冻结包含 21 份视野源文件和已登记的缓存补充，后续补取的材料未纳入该次评分。

~~~bash
set -eu
D=/root/autodl-tmp
cd "$D/lcw_clocked_order_kernel_20261211"
S="$D/lcw_pulse_state_response_20261211"
P=/root/miniconda3/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P" -B order.py --cached cached --fields field_snapshot \
  --legacy "$D/lcw_state_reuse_20261202/pulses" --irregular "$S/irregular" \
  --beas "$S/beas" --out runs/reproduce
"$P" -B verify.py runs/reproduce
"$P" -B irregular_order.py --irregular "$S/irregular" --out runs/irregular_reproduce
"$P" -B realize.py --irregular runs/irregular_reproduce --binary runs/reproduce --out runs/reduced_reproduce
"$P" -B verify_reduction.py runs/irregular_reproduce runs/reduced_reproduce
diff -qr runs/primary runs/reproduce
diff -qr runs/irregular runs/irregular_reproduce
diff -qr runs/reduced runs/reduced_reproduce
sha256sum -c runs/archive.sha256
~~~

[报告](REPORT.md) · [输入校验](input_receipt.json) · [文件哈希](archive.sha256)
