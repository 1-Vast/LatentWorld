set -eu
source env.sh
mkdir -p legacy
cd legacy
cp "$D/lcw_second_dynamics.iSPvq3sb/experiment.py" .
echo "a9cc8232c426b039385b9d118562b31e3d7202c2378fa7e5e55344f9de3ff8a7  experiment.py" | sha256sum -c -
"$P" experiment.py prepare
for study in Cuomo Jerber
do
  cmp "$study-bags.npz" "$D/lcw_second_dynamics.iSPvq3sb/$study-bags.npz"
done
"$P" experiment.py select
