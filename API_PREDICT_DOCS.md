# Dokumentasi API Prediksi Status Gizi Balita pake data dari puskesmas 



## Endpoint
**POST** `/predict`

## Request Headers
- `Content-Type: application/json`

## Payload (Request Body)
Field yang wajib dikirim:
- `Tgl_Lahir` (string, format `YYYY-MM-DD`)
- `Tanggal_Pengukuran` (string, format `YYYY-MM-DD`)
- `Jenis Kelamin Balita` (string, `Laki-Laki` atau `Perempuan`) 
- `Berat` (number, kg)
- `Tinggi` (number, cm)

Field opsional tapi tetap aja di isi tulis diinputannya
- `LiLA` (number, cm)

### Contoh Payload
```json
{
  "Tgl_Lahir": "2022-05-10",
  "Tanggal_Pengukuran": "2024-12-01",
  "Jenis Kelamin Balita": "Laki-Laki", 
  "Berat": 11.2,
  "Tinggi": 83.5,
  "LiLA": 14.0
}
```



## Response
### Sukses (200 OK)
Response berisi hasil prediksi untuk 3 target:
- `BB/TB`
- `BB/U`
- `TB/U`

### Contoh Response
```json
{
  "BB/TB": "Gizi Baik",
  "BB/U": "Berat Badan Normal",
  "TB/U": "Normal"
}
```

## Error Response
### 500 Internal Server Error
```json
{
  "detail": "<pesan error>"
}
```

## Catatan penting nih
- Pastikan format tanggal valid.
- Satuan: `Berat` dalam kg, `Tinggi` dan `LiLA` dalam cm.
