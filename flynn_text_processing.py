"""
Parallel Text Processing - Penerapan Taksonomi Flynn (SISD, SIMD, MISD, MIMD)
Mata Kuliah: Sistem Terdistribusi

Alur kerja (sama untuk semua metode):
    cleaning -> lowercase -> tokenisasi -> hapus stopword -> frekuensi kata

Pemetaan ke taksonomi Flynn:
    SISD  : satu proses, satu thread, satu dokumen pada satu waktu (baseline)
    SIMD  : satu instruksi NumPy dijalankan serentak pada banyak byte/token
    MIMD  : banyak worker (proses/thread) menjalankan instruksi sendiri-sendiri
            pada potongan dokumen yang berbeda (pola map-reduce)
    MIMD+SIMD : tiap proses MIMD memakai kernel SIMD di dalamnya (hybrid)
    MISD  : banyak analisis BERBEDA dijalankan pada aliran token YANG SAMA

Cara pakai:
    python flynn_text_processing.py                       # data sintetis
    python flynn_text_processing.py --data folder_txt/    # folder berisi *.txt
    python flynn_text_processing.py --data berita.csv --column isi
    python flynn_text_processing.py --sizes 100 500 --workers 2 4 --repeats 3
"""
import argparse
import csv
import os
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
import psutil

# --------------------------------------------------------------------------
# Data & konfigurasi bersama
# --------------------------------------------------------------------------
STOPWORDS = frozenset(
    "yang dan di ke dari dalam untuk pada dengan ini itu atau juga tidak akan "
    "adalah oleh sebagai karena telah sudah dapat para saat serta bahwa lebih "
    "mereka kami kita ada sebuah tersebut hingga namun setelah antara sebelum "
    "kepada secara bisa harus masih sangat belum hanya agar jika ketika".split()
)
STOP_ARR = np.array(sorted(STOPWORDS), dtype="S")

CONTENT_WORDS = (
    "pemerintah presiden menteri kebijakan ekonomi pertumbuhan inflasi harga "
    "energi listrik transportasi jalan tol pelabuhan bandara kereta pendidikan "
    "sekolah mahasiswa universitas kesehatan rumah sakit vaksin pasien dokter "
    "teknologi digital internet aplikasi data keamanan siber banjir gempa cuaca "
    "hujan bencana evakuasi warga desa kota provinsi jawa timur surabaya "
    "malang sidoarjo investasi industri ekspor impor pertanian padi jagung "
    "nelayan perikanan pariwisata wisatawan hotel budaya festival olahraga "
    "sepak bola atlet turnamen juara pertandingan stadion pemilu partai "
    "parlemen anggaran pajak bank rupiah saham pasar perusahaan karyawan "
    "upah lapangan kerja pelatihan inovasi riset penelitian lingkungan "
    "sampah hutan sungai energi surya angin tambang batubara minyak gas "
    "kebudayaan seni musik film teater museum perpustakaan komunitas relawan"
).split()


def make_synthetic_corpus(n_docs, words_per_doc=250, seed=42):
    """Korpus berita sintetis (ASCII) dengan huruf kapital, angka, tanda baca."""
    rng = random.Random(seed)
    stops = sorted(STOPWORDS)
    weights = [1.0 / (i + 1) ** 0.8 for i in range(len(CONTENT_WORDS))]
    docs = []
    for _ in range(n_docs):
        out = []
        for i in range(words_per_doc):
            w = rng.choice(stops) if rng.random() < 0.40 else rng.choices(
                CONTENT_WORDS, weights)[0]
            r = rng.random()
            if i == 0 or r < 0.05:
                w = w.capitalize()
            elif r < 0.06:
                w = w.upper()
            if rng.random() < 0.04:
                w += rng.choice([",", ".", ";", "!", "?", ")"])
            if rng.random() < 0.02:
                w += " " + str(rng.randint(1, 99999))
            out.append(w)
        docs.append(" ".join(out))
    return docs


def load_corpus(path, column=None):
    """Muat korpus nyata dari folder *.txt atau file CSV."""
    if os.path.isdir(path):
        docs = []
        for name in sorted(os.listdir(path)):
            if name.lower().endswith(".txt"):
                with open(os.path.join(path, name), encoding="utf-8",
                          errors="replace") as f:
                    docs.append(f.read())
        return docs
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        col = column or reader.fieldnames[-1]
        return [row[col] for row in reader if row.get(col)]


# --------------------------------------------------------------------------
# 1) SISD - satu instruction stream, satu data stream (baseline)
# --------------------------------------------------------------------------
_NON_LETTER = re.compile(r"[^a-z\s]")


def tokens_of(text):
    """Cleaning + lowercase + tokenisasi + stopword untuk SATU dokumen."""
    text = _NON_LETTER.sub(" ", text.lower())
    return [t for t in text.split() if t not in STOPWORDS]


def sisd(docs):
    counter = Counter()
    for doc in docs:                      # satu dokumen pada satu waktu
        counter.update(tokens_of(doc))
    return counter


# --------------------------------------------------------------------------
# 2) SIMD - satu instruksi vektor pada banyak elemen data sekaligus
#    Seluruh korpus dijadikan array byte (uint8). Setiap langkah di bawah
#    adalah operasi vektor NumPy (dijalankan dengan instruksi SIMD SSE/AVX):
#    lowercase+cleaning (mask), tokenisasi (deteksi batas), hash token ke
#    uint64, hapus stopword (searchsorted), dan frekuensi (unique+counts).
#    Token dibandingkan lewat hash 64-bit (bukan string) agar operasi
#    sort/lookup bekerja pada bilangan bulat yang ramah-SIMD.
# --------------------------------------------------------------------------
MAX_VEC_LEN = 32          # token lebih panjang -> jalur fallback skalar
_HASH_MUL = np.uint64(1099511628211)   # bilangan prima FNV (ganjil)


def _hash_tokens(a, starts, lens):
    """Hash polinomial 64-bit seluruh token sekaligus (vektor atas token)."""
    h = np.zeros(starts.size, dtype=np.uint64)
    last = a.size - 1
    for j in range(int(lens.max())):                     # <= MAX_VEC_LEN iterasi
        c = (a[np.minimum(starts + j, last)] | 32).astype(np.uint64)
        h = np.where(j < lens, h * _HASH_MUL + c, h)
    return h ^ (lens.astype(np.uint64) << np.uint64(56))  # campur panjang token


def _tokenize_vec(a):
    low = a | 32                                          # kapital -> kecil
    letter = (low >= 97) & (low <= 122)                   # hanya huruf a-z
    edge = np.diff(np.concatenate(([0], letter.view(np.int8), [0])))
    starts = np.flatnonzero(edge == 1)
    return starts, np.flatnonzero(edge == -1) - starts


def _stopword_hashes():
    blob = b"\n".join(sorted(w.encode() for w in STOPWORDS))
    a = np.frombuffer(blob, dtype=np.uint8)
    s, n = _tokenize_vec(a)
    return np.sort(_hash_tokens(a, s, n))


_STOP_HASH = _stopword_hashes()


def simd(docs):
    blob = "\n".join(docs).encode("utf-8", errors="replace")
    a = np.frombuffer(blob, dtype=np.uint8)
    if a.size == 0:
        return Counter()
    starts, lens = _tokenize_vec(a)
    counter = Counter()

    # token panjang (jarang) -> jalur skalar agar hasil identik dengan SISD
    for i in np.flatnonzero(lens > MAX_VEC_LEN):
        t = blob[starts[i]:starts[i] + lens[i]].lower().decode("ascii")
        if t not in STOPWORDS:
            counter[t] += 1
    short = lens <= MAX_VEC_LEN
    starts, lens = starts[short], lens[short]
    if starts.size == 0:
        return counter

    h = _hash_tokens(a, starts, lens)
    pos = np.minimum(np.searchsorted(_STOP_HASH, h), _STOP_HASH.size - 1)
    keep = _STOP_HASH[pos] != h                      # stopword: lookup vektor
    h, starts, lens = h[keep], starts[keep], lens[keep]
    if h.size == 0:
        return counter

    uniq, first, cnt = np.unique(h, return_index=True, return_counts=True)
    for i, c in zip(first.tolist(), cnt.tolist()):
        counter[blob[starts[i]:starts[i] + lens[i]].lower().decode("ascii")] += c
    return counter


# --------------------------------------------------------------------------
# 3) MIMD - banyak worker, tiap worker instruksi & data sendiri (map-reduce)
# --------------------------------------------------------------------------
def split_chunks(docs, n):
    k, m = divmod(len(docs), n)
    chunks, start = [], 0
    for i in range(n):
        end = start + k + (1 if i < m else 0)
        chunks.append(docs[start:end])
        start = end
    return [c for c in chunks if c]


def merge(counters):
    total = Counter()
    for c in counters:                    # tahap reduction (koordinasi)
        total.update(c)
    return total


def mimd_threads(docs, workers):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return merge(ex.map(sisd, split_chunks(docs, workers)))


def mimd_processes(docs, workers):
    with Pool(processes=workers) as pool:
        return merge(pool.map(sisd, split_chunks(docs, workers)))


def mimd_simd_hybrid(docs, workers):
    """MIMD antar-proses + SIMD di dalam tiap proses."""
    with Pool(processes=workers) as pool:
        return merge(pool.map(simd, split_chunks(docs, workers)))


# --------------------------------------------------------------------------
# 4) MISD - banyak instruction stream, SATU data stream yang sama
#    Aliran token yang sama dianalisis serentak oleh tiga analisis berbeda.
#    (MISD murni nyaris tidak ada di perangkat keras komersial; di sini
#     dipakai sebagai emulasi perangkat lunak untuk multi-analisis.)
# --------------------------------------------------------------------------
def analyzer_unigram(tokens):
    return Counter(tokens)


def analyzer_bigram(tokens):
    return Counter(zip(tokens, tokens[1:]))


def analyzer_stats(tokens):
    uniq = set(tokens)
    return {
        "total_token": len(tokens),
        "token_unik": len(uniq),
        "type_token_ratio": round(len(uniq) / max(len(tokens), 1), 4),
        "rata2_panjang": round(sum(map(len, tokens)) / max(len(tokens), 1), 3),
    }


ANALYZERS = (analyzer_unigram, analyzer_bigram, analyzer_stats)


def prepare_stream(docs):
    stream = []
    for d in docs:
        stream.extend(tokens_of(d))
    return stream


def misd_sequential(stream):
    return [f(stream) for f in ANALYZERS]


def misd_parallel(stream):
    with ProcessPoolExecutor(max_workers=len(ANALYZERS)) as ex:
        futures = [ex.submit(f, stream) for f in ANALYZERS]
        return [f.result() for f in futures]


# --------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------
def timed(fn, *args, repeats=3):
    """Waktu terbaik dari N kali jalan + utilisasi CPU sistem pada run itu."""
    best_t, best_cpu, result = float("inf"), 0.0, None
    for _ in range(repeats):
        psutil.cpu_percent(interval=None)        # reset penghitung
        t0 = time.perf_counter()
        result = fn(*args)
        t = time.perf_counter() - t0
        cpu = psutil.cpu_percent(interval=None)
        if t < best_t:
            best_t, best_cpu = t, cpu
    return best_t, best_cpu, result


def run_benchmark(docs_all, sizes, workers_list, repeats):
    rows = []
    for size in sizes:
        docs = docs_all[:size]
        if len(docs) < size:
            print(f"[lewati] dataset hanya {len(docs)} dokumen (< {size})")
            continue
        t_seq, cpu_seq, ref = timed(sisd, docs, repeats=repeats)
        rows.append([size, "SISD (sequential)", 1, t_seq, 1.0, 100.0, cpu_seq, True])

        t, cpu, res = timed(simd, docs, repeats=repeats)
        rows.append([size, "SIMD (NumPy)", 1, t, t_seq / t, t_seq / t * 100, cpu, res == ref])

        for w in workers_list:
            for label, fn in (("MIMD thread", mimd_threads),
                              ("MIMD proses", mimd_processes),
                              ("MIMD+SIMD hybrid", mimd_simd_hybrid)):
                t, cpu, res = timed(fn, docs, w, repeats=repeats)
                sp = t_seq / t
                rows.append([size, label, w, t, sp, sp / w * 100, cpu, res == ref])

        # MISD: bandingkan 3 analisis berurutan vs. paralel pada aliran sama
        stream = prepare_stream(docs)
        t_ms, cpu_ms, _ = timed(misd_sequential, stream, repeats=repeats)
        t_mp, cpu_mp, _ = timed(misd_parallel, stream, repeats=repeats)
        rows.append([size, "MISD analisis berurutan", 1, t_ms, 1.0, 100.0, cpu_ms, True])
        rows.append([size, "MISD 3 analisis paralel", len(ANALYZERS), t_mp,
                     t_ms / t_mp, t_ms / t_mp / len(ANALYZERS) * 100, cpu_mp, True])
    return rows


def print_table(rows):
    head = ["Dokumen", "Metode", "Worker", "Waktu(s)", "Speedup", "Efisiensi%", "CPU%", "Valid"]
    print("\n" + " | ".join(f"{h:<24}" if i == 1 else f"{h:>10}" for i, h in enumerate(head)))
    print("-" * 112)
    for r in rows:
        print(f"{r[0]:>10} | {r[1]:<24} | {r[2]:>10} | {r[3]:>10.4f} | "
              f"{r[4]:>10.2f} | {r[5]:>10.1f} | {r[6]:>10.1f} | {'OK' if r[7] else 'BEDA':>10}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="folder *.txt atau file .csv (default: sintetis)")
    ap.add_argument("--column", help="nama kolom teks pada CSV")
    ap.add_argument("--sizes", type=int, nargs="+", default=[100, 500, 1000, 5000])
    ap.add_argument("--workers", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="hasil_benchmark.csv")
    args = ap.parse_args()

    docs_all = (load_corpus(args.data, args.column) if args.data
                else make_synthetic_corpus(max(args.sizes)))
    print(f"CPU logis: {os.cpu_count()} | dokumen tersedia: {len(docs_all)} | "
          f"sumber: {'data nyata' if args.data else 'sintetis'}")

    rows = run_benchmark(docs_all, args.sizes, args.workers, args.repeats)
    print_table(rows)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dokumen", "metode", "worker", "waktu_detik", "speedup",
                    "efisiensi_persen", "cpu_persen", "hasil_valid"])
        w.writerows(rows)
    print(f"\nHasil disimpan ke {args.out}")


if __name__ == "__main__":
    main()
