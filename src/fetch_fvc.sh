#!/usr/bin/env bash
# Unduh dataset FVC yang tersedia publik.
# Himpunan B adalah sampel kecil resmi dari tiap basis data FVC: 10 jari x 8 citra.
# Cukup untuk menambah subjek dan pasangan genuine secara nyata.
set -u

DEST="E:/datasets/fingerprint/fvc"
mkdir -p "$DEST"
cd "$DEST" || exit 1

# pasangan: nama|url
SETS="
fvc2000_db1b|http://bias.csr.unibo.it/fvc2000/Downloads/DB1_B.zip
fvc2000_db2b|http://bias.csr.unibo.it/fvc2000/Downloads/DB2_B.zip
fvc2000_db3b|http://bias.csr.unibo.it/fvc2000/Downloads/DB3_B.zip
fvc2000_db4b|http://bias.csr.unibo.it/fvc2000/Downloads/DB4_B.zip
fvc2002_db1b|http://bias.csr.unibo.it/fvc2002/Downloads/DB1_B.zip
fvc2002_db2b|http://bias.csr.unibo.it/fvc2002/Downloads/DB2_B.zip
fvc2002_db3b|http://bias.csr.unibo.it/fvc2002/Downloads/DB3_B.zip
fvc2002_db4b|http://bias.csr.unibo.it/fvc2002/Downloads/DB4_B.zip
fvc2004_db1b|http://bias.csr.unibo.it/fvc2004/Downloads/DB1_B.zip
fvc2004_db2b|http://bias.csr.unibo.it/fvc2004/Downloads/DB2_B.zip
fvc2004_db3b|http://bias.csr.unibo.it/fvc2004/Downloads/DB3_B.zip
fvc2004_db4b|http://bias.csr.unibo.it/fvc2004/Downloads/DB4_B.zip
"

echo "$SETS" | while IFS='|' read -r name url; do
  [ -z "$name" ] && continue
  if [ -f "$name.zip" ] && [ -s "$name.zip" ]; then
    echo "LEWATI $name (sudah ada)"
    continue
  fi
  echo "UNDUH $name"
  curl.exe -sSL --max-time 900 --retry 2 -o "$name.zip" "$url" || echo "GAGAL $name"
  if [ -f "$name.zip" ]; then
    sz=$(stat -c%s "$name.zip" 2>/dev/null || echo 0)
    echo "  ukuran $sz byte"
    if [ "$sz" -lt 1000 ]; then
      echo "  terlalu kecil, hapus"
      rm -f "$name.zip"
    fi
  fi
done

echo "SELESAI_UNDUH_FVC"
