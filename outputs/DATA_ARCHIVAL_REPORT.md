# Informe de Compresión Sin Pérdida y Verificación Criptográfica (`data.tar.xz`)

- **Fecha de verificación (UTC):** `2026-12-23T16:59:58.544451+00:00`
- **Payload original (`raw/` + `data_optimized/`):** `6` archivos · **`170,438,688` bytes (`162.54 MiB`)**
- **Peso de estos 6 archivos dentro del ZIP original:** `48,025,323` bytes (`45.80 MiB`)
- **Archivo único seleccionado (máxima densidad):** **`data.tar.xz`** (`36,937,844` bytes · **`35.23 MiB`**)
- **SHA-256 de `data.tar.xz`:** `d5674d3d31bc19cc3ba035b3bd410f6c8991ca919652690a3557b7c535835ce0`
- **Resultado de auditoría en extracción real:** **`100%` coincidencia SHA-256** · `0` errores · `0` archivos faltantes · `0` archivos extra (`1.98 s` de descompresión)

---

## 1. Benchmark Empírico de Compresión Sin Pérdida

Todos los formatos se ejecutaron con `bsdtar 3.8.9` (`libzstd 1.5.7` / `liblzma 5.8.3`) nativo de Windows sobre exactamente las mismas carpetas `raw/` y `data_optimized/`:

| Formato / Archivo | Algoritmo y Nivel | Tamaño Final | Ratio vs. Sin Comprimir | Reducción | Ahorro vs. ZIP Original | Tiempo Compresión |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Referencia ZIP original (6 datos) | Deflate (por archivo) | `45.80 MiB` (`48,025,323 B`) | `3.55×` | `-71.82%` | Baseline | — |
| `data.tar.zst` | `tar` + Zstandard nivel `22` (ultra) | `37.33 MiB` (`39,139,175 B`) | `4.35×` | `-77.04%` | `-8.47 MiB` (`-18.5%`) | `382.02 s` |
| **`data.tar.xz` ★ Seleccionado** | **`tar` + XZ/LZMA2 nivel `9` (sólido)** | **`35.23 MiB` (`36,937,844 B`)** | **`4.61×`** | **`-78.33%`** | **`-10.57 MiB` (`-23.1%`)** | **`93.07 s`** |
| `data.7z` | 7-Zip LZMA2 nivel `9` (`bsdtar`) | `35.23 MiB` (`36,943,921 B`) | `4.61×` | `-78.32%` | `-10.57 MiB` (`-23.1%`) | `93.28 s` |

**Criterio de selección:** `data.tar.xz` logró la **mayor densidad absoluta** (`6,077 B` menor que `data.7z` y `2.10 MiB` menor que `data.tar.zst`), comprimió **4.1× más rápido** que Zstandard nivel 22, descomprimió el bloque completo de `162.54 MiB` en **`1.98 s`** y es extraíble de forma nativa sin software adicional en Windows 10/11, Linux y macOS.

---

## 2. Verificación Real en Directorio Temporal (SHA-256, Filas y Esquema)

Se extrajo `data.tar.xz` en un directorio temporal aislado y se contrastó cada archivo extraído frente al manifiesto original (`outputs/data_sha256_manifest.json`):

| Archivo | Bytes Exactos | Filas | Columnas | SHA-256 (Original == Extraído) | Estado |
| :--- | ---: | ---: | :---: | :--- | :---: |
| `data_optimized/sample_submission.parquet` | `1,771,458` | `299,984` | `2` | `e7375ca8e923ab9d6797c6cae93c62cba100e2127edaa1e23f7409e9e2218e58` | ✅ Match |
| `data_optimized/test.parquet` | `6,447,606` | `299,984` | `25` | `c0c65851fad0fa266f422b6d54848ef8e63398ae57e940f74dcf39c7bc198424` | ✅ Match |
| `data_optimized/train.parquet` | `14,218,815` | `699,960` | `26` | `57d576048debe1017b05a7510387c1026b192c5332e175b15ecff5963ed0c059` | ✅ Match |
| `raw/sample_submission.csv` | `8,399,564` | `299,984` | `2` | `13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa` | ✅ Match |
| `raw/test.csv` | `41,068,069` | `299,984` | `25` | `10f516959020357b565abaaa4fd25baae97fc2f536d0805695bb7cc15c1660f0` | ✅ Match |
| `raw/train.csv` | `98,533,176` | `699,960` | `26` | `87eaa10b8d17a7e4f657b8da1c66242431338bdd8b6ad45861521ac0c0e9fbd5` | ✅ Match |

*Verificación adicional de esquema:* los 3 CSV (`raw/`) y los 3 Parquet v2 (`data_optimized/`, magia `PAR1` validada en cabecera y pie) conservaron esquemas idénticos (`train`: 26 columnas con `is_fraud`; `test`: 25 columnas; `sample_submission`: 2 columnas `id, is_fraud`).

---

## 3. Comandos Exactos de Reproducción y Verificación

### Empaquetado (desde la raíz del repositorio)
```bash
tar -J --options xz:compression-level=9 -cf outputs/data.tar.xz raw data_optimized
```

### Descompresión y verificación SHA-256 (Linux / macOS / Git Bash)
```bash
# 1. Verificar el paquete antes de extraer
echo "d5674d3d31bc19cc3ba035b3bd410f6c8991ca919652690a3557b7c535835ce0  outputs/data.tar.xz" | sha256sum -c -

# 2. Extraer en carpeta temporal (o en la raíz del repo con -C .)
mkdir -p /tmp/verify_fraud && tar -J -xf outputs/data.tar.xz -C /tmp/verify_fraud

# 3. Validar los 6 hashes SHA-256 uno por uno
(cd /tmp/verify_fraud && sha256sum -c "$OLDPWD/outputs/data_sha256_manifest.sha256")
```

### Descompresión y verificación SHA-256 (Windows PowerShell)
```powershell
# 1. Verificar el hash del archivo único outputs/data.tar.xz
(Get-FileHash .\outputs\data.tar.xz -Algorithm SHA256).Hash.ToLower() -eq "d5674d3d31bc19cc3ba035b3bd410f6c8991ca919652690a3557b7c535835ce0"

# 2. Extraer raw/ y data_optimized/ en la raíz del proyecto
tar -J -xf .\outputs\data.tar.xz -C .

# 3. Validar cada archivo contra outputs/data_sha256_manifest.sha256
Get-Content .\outputs\data_sha256_manifest.sha256 | ForEach-Object {
    $parts = $_ -split '\s+'
    $actual = (Get-FileHash $parts[1] -Algorithm SHA256).Hash.ToLower()
    [PSCustomObject]@{ File = $parts[1]; Match = ($actual -eq $parts[0]) }
} | Format-Table -AutoSize
```
