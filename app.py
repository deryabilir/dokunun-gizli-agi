import glob
import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree

st.set_page_config(page_title="Dokunun Gizli Ağı | TÜBİTAK 2204-B", layout="wide")

# ================================================================
# SABİTLER
# ================================================================
T, I, S = 1, 2, 3
ISIM = {T: "Tümör/epitel", I: "Bağışıklık", S: "Stroma"}
RENK = {T: "#8e44ad", I: "#27ae60", S: "#e67e22"}
UYARI = ("Bu site eğitim ve araştırma amaçlıdır. Hastalık teşhisi koymaz, "
         "tedavi önerisi sunmaz ve klinik karar yerine geçmez.")
KAYNAK_ADI = {"consep": "CoNSeP", "crag": "CRAG", "dpath": "DigestPath",
              "glas": "GlaS", "pannuke": "PanNuke", "tcga": "TCGA"}
AG_ACIKLAMA = {
    "Delaunay Üçgenlemesi": "Noktaları üçgenleyerek her noktayı en yakın komşularına bağlar.",
    "Gabriel Grafı": "İki hücreyi çap kabul eden çemberin içinde başka hücre yoksa bağlar.",
    "Göreli Komşuluk (RNG)": "Üçüncü bir hücre ikisine de daha yakın değilse bağlar.",
    "En Kısa Örten Ağaç (MST)": "Tüm hücreleri döngüsüz, en kısa toplam mesafeyle bağlar.",
    "k-En Yakın Komşu (k=6)": "Her hücreyi en yakın 6 komşusuna bağlar.",
    "Sabit Yarıçap": "En yakın komşu mesafesinin medyanının 2 katı içindekileri bağlar.",
}
AG_SIRA = list(AG_ACIKLAMA.keys())

DOKU_ADI = {"colon": "Kolon", "breast": "Meme", "kidney": "Böbrek",
            "lung": "Akciğer", "skin": "Deri"}

# PanNuke üç fold sonuçları (bölge içi karıştırma, 64px kare)
PANNUKE_SONUCLAR = pd.DataFrame({
    "Ağ": ["Delaunay","Gabriel","RNG","MST","k-NN (k=6)","Sabit Yarıçap"]*3,
    "Fold": ["Fold 1"]*6 + ["Fold 2"]*6 + ["Fold 3"]*6,
    "N": [7080]*6 + [6956]*6 + [6859]*6,
    "Gerçek B": [91.51,91.74,91.60,91.91,91.31,95.07,
                  93.19,94.00,94.66,95.48,92.91,95.38,
                  89.61,89.50,89.39,89.47,89.75,93.06],
    "Karışık B": [91.17,91.56,91.74,92.05,91.28,94.90,
                   91.89,92.51,92.89,92.80,91.93,94.07,
                   88.77,89.28,89.67,89.98,89.46,92.35],
    "Fark": [0.34,0.18,-0.14,-0.14,0.02,0.18,
             1.30,1.49,1.77,2.67,0.98,1.31,
             0.85,0.22,-0.28,-0.51,0.28,0.70],
    "p": [0.204,0.348,0.562,0.592,0.488,0.294,
          0.010,0.010,0.010,0.010,0.030,0.010,
          0.030,0.376,0.654,0.743,0.267,0.099],
})


# ================================================================
# VERİ İŞLEVLERİ
# ================================================================
def goster(yol):
    ad = yol.split("/")[-1].replace(".csv", "")
    parca = ad.split("_")
    if len(parca) == 2 and parca[0] in KAYNAK_ADI:
        return f"Lizard-{KAYNAK_ADI[parca[0]]}-{parca[1]}"
    if ad.startswith("pannuke_"):
        doku = ad.replace("pannuke_", "")
        return f"PanNuke-{DOKU_ADI.get(doku, doku.title())}"
    return ad


def doku_uret(senaryo, n, seed):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 1000, (n, 2))
    d = np.hypot(xy[:, 0] - 500, xy[:, 1] - 500)
    if senaryo.startswith("Negatif"):
        lab = rng.choice([T, I, S], n, p=[0.35, 0.35, 0.30])
    else:
        lab = np.where(d < 250, T, np.where(d < 320, S, I))
        flip = rng.random(n) < 0.05
        lab[flip] = rng.choice([T, I, S], flip.sum())
        if senaryo.startswith("Kısmi"):
            ang = np.arctan2(xy[:, 1] - 500, xy[:, 0] - 500)
            gate = (np.abs(ang - 0.8) < 0.35) | (np.abs(ang + 2.2) < 0.35)
            lab[(d >= 250) & (d < 320) & gate] = I
    return xy, lab.astype(int)


@st.cache_data
def kesit_yukle(yol):
    d = pd.read_csv(yol)
    xy = d[["x", "y"]].values.astype(float)
    xy = xy + np.random.default_rng(0).normal(0, 1e-6, xy.shape)
    lab = d["sinif"].values.astype(int)
    return xy, lab


@st.cache_data
def tum_kesitler(yollar):
    satir = []
    for y in yollar:
        _, s = kesit_yukle(y)
        c = [int((s == k).sum()) for k in (T, I, S)]
        satir.append({
            "Sitedeki ad": goster(y), "Dosya": y.split("/")[-1],
            "Toplam": len(s), "Tümör/epitel": c[0],
            "Bağışıklık": c[1], "Stroma": c[2],
            "Uygun": "✓" if min(c) >= 20 else "✗",
        })
    return pd.DataFrame(satir)


# ================================================================
# AĞ İŞLEVLERİ (6 AĞ)
# ================================================================
def ag_delaunay(xy):
    tri = Delaunay(xy)
    hm = np.zeros(len(xy), bool)
    hm[np.unique(tri.convex_hull)] = True
    s = tri.simplices
    e = np.vstack([s[:, [0, 1]], s[:, [1, 2]], s[:, [0, 2]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    return e, hm


def tum_aglari_kur(xy):
    e_del, hm = ag_delaunay(xy)
    tree = cKDTree(xy)

    # Gabriel
    mid = 0.5 * (xy[e_del[:, 0]] + xy[e_del[:, 1]])
    d_del = np.linalg.norm(xy[e_del[:, 0]] - xy[e_del[:, 1]], axis=1)
    rad = 0.5 * d_del
    keep_gg = []
    for (u, v), m, r in zip(e_del, mid, rad):
        pts = tree.query_ball_point(m, r * (1.0 + 1e-9))
        keep_gg.append(all(p == u or p == v for p in pts))
    e_gg = e_del[np.array(keep_gg, dtype=bool)]

    # RNG
    d_gg = np.linalg.norm(xy[e_gg[:, 0]] - xy[e_gg[:, 1]], axis=1)
    keep_rng = []
    for (u, v), d in zip(e_gg, d_gg):
        tol = d * (1.0 - 1e-9)
        cand = tree.query_ball_point(xy[u], tol)
        ok = True
        for w in cand:
            if w != u and w != v and np.linalg.norm(xy[w] - xy[v]) < tol:
                ok = False
                break
        keep_rng.append(ok)
    e_rng = e_gg[np.array(keep_rng, dtype=bool)]

    # MST
    n_pts = len(xy)
    g_sp = coo_matrix((np.maximum(d_del, 1e-9), (e_del[:, 0], e_del[:, 1])),
                       shape=(n_pts, n_pts))
    mst = minimum_spanning_tree(g_sp)
    r_idx, c_idx = mst.nonzero()
    e_mst = np.unique(np.sort(np.column_stack([r_idx, c_idx]), axis=1), axis=0)

    # k-NN
    k_komsu = min(6, n_pts - 1)
    _, idx = tree.query(xy, k=k_komsu + 1)
    kaynak = np.repeat(np.arange(n_pts), k_komsu)
    hedef = idx[:, 1:].ravel()
    e_knn = np.unique(np.sort(np.column_stack([kaynak, hedef]), axis=1), axis=0)
    e_knn = e_knn[e_knn[:, 0] != e_knn[:, 1]]

    # Sabit yarıçap
    d1, _ = tree.query(xy, k=2)
    R = 2 * np.median(d1[:, 1])
    pairs = tree.query_pairs(R)
    e_sr = np.array(sorted(pairs), dtype=int).reshape(-1, 2) if pairs else np.empty((0, 2), int)

    return {
        "Delaunay Üçgenlemesi": e_del,
        "Gabriel Grafı": e_gg,
        "Göreli Komşuluk (RNG)": e_rng,
        "En Kısa Örten Ağaç (MST)": e_mst,
        "k-En Yakın Komşu (k=6)": e_knn,
        "Sabit Yarıçap": e_sr,
    }, hm, R


# ================================================================
# ANALİZ İŞLEVLERİ
# ================================================================
def tur_maskeleri(e, lab, hm):
    a, b = e[:, 0], e[:, 1]
    ok = ~(hm[a] | hm[b])
    la, lb = lab[a], lab[b]
    is_ = ok & (((la == I) & (lb == S)) | ((la == S) & (lb == I)))
    it = ok & (((la == I) & (lb == T)) | ((la == T) & (lb == I)))
    return is_, it


def bariyer(e, lab, hm):
    if len(e) == 0:
        return np.nan
    is_, it = tur_maskeleri(e, lab, hm)
    nis, nit = is_.sum(), it.sum()
    return 100.0 * nis / (nis + nit) if nis + nit > 0 else np.nan


def bolge_perm_test(e, lab, hm, xy, n, rng, kare=64):
    obs = bariyer(e, lab, hm)
    if len(e) == 0 or np.isnan(obs):
        return np.nan, np.array([]), np.nan, np.nan, np.nan
    x_b = (xy[:, 0] // kare).astype(int)
    y_b = (xy[:, 1] // kare).astype(int)
    kare_id = x_b * 10000 + y_b
    kare_uyeler = [np.where(kare_id == k)[0] for k in np.unique(kare_id)]
    ic = ~(hm[e[:, 0]] | hm[e[:, 1]])
    a, b = e[ic, 0], e[ic, 1]
    null = []
    for _ in range(n):
        p_lab = lab.copy()
        for members in kare_uyeler:
            if len(members) > 1:
                p_lab[members] = rng.permutation(p_lab[members])
        la, lb = p_lab[a], p_lab[b]
        nis = (((la == I) & (lb == S)) | ((la == S) & (lb == I))).sum()
        nit = (((la == I) & (lb == T)) | ((la == T) & (lb == I))).sum()
        if nis + nit > 0:
            null.append(100.0 * nis / (nis + nit))
    null = np.array(null)
    if len(null) == 0:
        return obs, null, np.nan, np.nan, np.nan
    mu, sd = null.mean(), null.std()
    z = (obs - mu) / sd if sd > 0 else np.nan
    p = (np.sum(np.abs(null - mu) >= abs(obs - mu)) + 1) / (len(null) + 1)
    return obs, null, mu, z, p


def global_perm_test(e, lab, hm, n, rng):
    obs = bariyer(e, lab, hm)
    if len(e) == 0 or np.isnan(obs):
        return np.nan, np.nan, np.nan
    ic = ~(hm[e[:, 0]] | hm[e[:, 1]])
    a, b = e[ic, 0], e[ic, 1]
    null = []
    for _ in range(n):
        p_lab = rng.permutation(lab)
        la, lb = p_lab[a], p_lab[b]
        nis = (((la == I) & (lb == S)) | ((la == S) & (lb == I))).sum()
        nit = (((la == I) & (lb == T)) | ((la == T) & (lb == I))).sum()
        if nis + nit > 0:
            null.append(100.0 * nis / (nis + nit))
    null = np.array(null)
    if len(null) == 0:
        return obs, np.nan, np.nan
    mu, sd = null.mean(), null.std()
    z = (obs - mu) / sd if sd > 0 else np.nan
    return obs, mu, z


def bootstrap_ga(e, lab, hm, xy, n_boot=1000, rng=None, blok=256):
    if rng is None:
        rng = np.random.default_rng(42)
    obs = bariyer(e, lab, hm)
    if len(e) == 0 or np.isnan(obs):
        return np.nan, np.nan, np.nan
    is_, it = tur_maskeleri(e, lab, hm)
    mx = (xy[e[:, 0], 0] + xy[e[:, 1], 0]) / 2
    my = (xy[e[:, 0], 1] + xy[e[:, 1], 1]) / 2
    bx, by = (mx // blok).astype(int), (my // blok).astype(int)
    edge_blok = bx * 10000 + by
    uniq_b = np.unique(edge_blok)
    nis_blok = np.zeros(len(uniq_b))
    nit_blok = np.zeros(len(uniq_b))
    for i, b in enumerate(uniq_b):
        m = edge_blok == b
        nis_blok[i] = is_[m].sum()
        nit_blok[i] = it[m].sum()
    boot = []
    for _ in range(n_boot):
        s = rng.integers(0, len(uniq_b), size=len(uniq_b))
        nis, nit = nis_blok[s].sum(), nit_blok[s].sum()
        if nis + nit > 0:
            boot.append(100.0 * nis / (nis + nit))
    boot = np.array(boot)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return obs, lo, hi


def kume_bilgi(e, lab):
    a, b = e[:, 0], e[:, 1]
    n = len(lab)
    ii = (lab[a] == I) & (lab[b] == I)
    g = coo_matrix((np.ones(ii.sum()), (a[ii], b[ii])), shape=(n, n))
    _, cl = connected_components(g, directed=False)
    boyut = np.bincount(cl)
    temas = np.zeros(n, bool)
    temas[a[(lab[a] == I) & (lab[b] == T)]] = True
    temas[b[(lab[a] == T) & (lab[b] == I)]] = True
    kume = [k for k in np.unique(cl[temas]) if boyut[k] >= 2]
    return len(kume), (max(boyut[k] for k in kume) if kume else 0)


def kume_maskesi(e, lab):
    a, b = e[:, 0], e[:, 1]
    n = len(lab)
    ii = (lab[a] == I) & (lab[b] == I)
    g = coo_matrix((np.ones(ii.sum()), (a[ii], b[ii])), shape=(n, n))
    _, cl = connected_components(g, directed=False)
    boyut = np.bincount(cl)
    temas = np.zeros(n, bool)
    temas[a[(lab[a] == I) & (lab[b] == T)]] = True
    temas[b[(lab[a] == T) & (lab[b] == I)]] = True
    kume = [k for k in np.unique(cl[temas]) if boyut[k] >= 2]
    return np.isin(cl, kume) & (lab == I)


# ================================================================
# GÖRSELLEŞTİRME
# ================================================================
def harita(xy, lab, e, hm, baslik=""):
    fig, ax = plt.subplots(figsize=(6, 6))
    is_, it = tur_maskeleri(e, lab, hm)
    for m, c in ((is_, "#2980b9"), (it, "#c0392b")):
        if m.any():
            seg = np.stack([xy[e[m, 0]], xy[e[m, 1]]], axis=1)
            ax.add_collection(LineCollection(seg, colors=c, linewidths=0.8, alpha=0.7))
    for k in (T, I, S):
        ax.scatter(xy[lab == k, 0], xy[lab == k, 1], s=12, c=RENK[k], label=ISIM[k])
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")
    ax.legend(loc="upper right", fontsize=7)
    if baslik:
        ax.set_title(baslik, fontsize=10)
    return fig


def nokta_haritasi(xy, lab):
    fig, ax = plt.subplots(figsize=(5, 5))
    for k in (T, I, S):
        ax.scatter(xy[lab == k, 0], xy[lab == k, 1], s=8, c=RENK[k], label=ISIM[k])
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xlabel("x (piksel)")
    ax.set_ylabel("y (piksel)")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title("Her nokta bir hücre çekirdeği", fontsize=10)
    return fig


def cubuk_grafik(sayim, toplam):
    fig, ax = plt.subplots(figsize=(5, 4))
    adlar = [ISIM[k] for k in (T, I, S)]
    sayilar = [sayim[a] for a in adlar]
    cubuk = ax.bar(adlar, sayilar, color=[RENK[k] for k in (T, I, S)])
    for r, s_ in zip(cubuk, sayilar):
        ax.text(r.get_x() + r.get_width()/2, r.get_height(),
                f"{s_}\n(%{100*s_/toplam:.0f})", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Hücre sayısı")
    ax.set_ylim(0, max(sayilar)*1.25)
    ax.set_title("Hücre grupları", fontsize=10)
    return fig


def stres(xy, lab, duzeyler, tur, tekrar, rng, nn):
    ort, sap = [], []
    if tur == "etiket":
        e, hm = ag_delaunay(xy)
    for s in duzeyler:
        v = []
        for _ in range(tekrar):
            if tur == "konum":
                e, hm = ag_delaunay(xy + rng.normal(0, s*nn, xy.shape))
                v.append(bariyer(e, lab, hm))
            else:
                lab2 = lab.copy()
                k = int(len(lab)*s/100)
                idx = rng.choice(len(lab), k, replace=False)
                lab2[idx] = (lab[idx]-1+rng.integers(1,3,k)) % 3 + 1
                v.append(bariyer(e, lab2, hm))
        ort.append(np.nanmean(v))
        sap.append(np.nanstd(v))
    return np.array(ort), np.array(sap)


def voronoi_haritasi(xy, lab):
    from scipy.spatial import Voronoi
    from matplotlib.collections import PolyCollection
    ek = np.array([[-1e6,-1e6],[-1e6,1e6],[1e6,-1e6],[1e6,1e6]])
    vor = Voronoi(np.vstack([xy, ek]))
    poligon, renk = [], []
    for i in range(len(xy)):
        reg = vor.regions[vor.point_region[i]]
        if len(reg) == 0 or -1 in reg:
            continue
        poligon.append(vor.vertices[reg])
        renk.append(RENK[lab[i]])
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.add_collection(PolyCollection(poligon, facecolors=renk,
        edgecolors="white", linewidths=0.3, alpha=0.65))
    ax.set_xlim(xy[:,0].min(), xy[:,0].max())
    ax.set_ylim(xy[:,1].max(), xy[:,1].min())
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Voronoi bölgeleri", fontsize=10)
    return fig


def yogunluk_haritasi(xy, lab):
    xmin, xmax = xy[:,0].min(), xy[:,0].max()
    ymin, ymax = xy[:,1].min(), xy[:,1].max()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, k, cm in zip(axes, (T,I,S), ("Purples","Greens","Oranges")):
        hb = ax.hexbin(xy[lab==k,0], xy[lab==k,1], gridsize=18, cmap=cm,
                       mincnt=1, extent=(xmin,xmax,ymin,ymax))
        ax.set_xlim(xmin,xmax)
        ax.set_ylim(ymax,ymin)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(ISIM[k], fontsize=10)
        fig.colorbar(hb, ax=ax, shrink=0.7, label="hücre sayısı")
    return fig


def uzaklik_haritasi(xy, lab):
    tum = xy[lab==T]
    bag = xy[lab==I]
    d, _ = cKDTree(tum).query(bag)
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(xy[lab==S,0], xy[lab==S,1], s=6, c=RENK[S], alpha=0.25)
    ax.scatter(tum[:,0], tum[:,1], s=8, c=RENK[T], alpha=0.35, label=ISIM[T])
    sc = ax.scatter(bag[:,0], bag[:,1], c=d, cmap="viridis_r", s=16)
    fig.colorbar(sc, ax=ax, shrink=0.7, label="en yakın tümör/epitel adayına uzaklık (px)")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")
    ax.set_title("Bağışıklık hücreleri: tümör/epitel adayına uzaklık", fontsize=10)
    return fig, float(np.median(d))


def kume_haritasi(xy, lab, e):
    m = kume_maskesi(e, lab)
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(xy[lab==S,0], xy[lab==S,1], s=8, c=RENK[S], alpha=0.25, label=ISIM[S])
    ax.scatter(xy[lab==T,0], xy[lab==T,1], s=10, c=RENK[T], alpha=0.5, label=ISIM[T])
    ax.scatter(xy[(lab==I)&~m,0], xy[(lab==I)&~m,1], s=10, c=RENK[I],
               alpha=0.35, label="Bağışıklık (diğer)")
    ax.scatter(xy[m,0], xy[m,1], s=30, c="#c0392b", edgecolors="k",
               linewidths=0.4, label="Tümöre komşu bağışıklık kümesi")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")
    ax.legend(loc="upper right", fontsize=7)
    ax.set_title("Tümöre komşu bağışıklık kümeleri (≥2 hücre)", fontsize=10)
    return fig, int(m.sum())


def rapor_uret(xy, lab, e, hm, obs, mu, z, p, ga_lo, ga_hi, R, doku_adi):
    is_, it = tur_maskeleri(e, lab, hm)
    ks, km = kume_bilgi(e, lab)
    return f"""DOKUNUN GIZLI AĞI — ANALİZ RAPORU
{'='*50}
Doku: {doku_adi}
Toplam hücre: {len(lab)}
  Tümör/epitel: {int((lab==T).sum())}
  Bağışıklık:   {int((lab==I).sum())}
  Stroma:       {int((lab==S).sum())}

SABIT YARIÇAP: {R:.1f} px

SONUÇLAR
{'-'*50}
Bariyer skoru B:        %{obs:.2f}
Şans beklentisi (bölge içi): %{mu:.2f}
Fark:                   {obs-mu:+.2f} puan
Z skoru:                {z:.2f}
p değeri:               {p:.4f}
B %95 güven aralığı:    [{ga_lo:.2f} ; {ga_hi:.2f}]

KENAR SAYILARI
  Bağışıklık-Stroma: {int(is_.sum())}
  Bağışıklık-Tümör:  {int(it_.sum())}

TÜMÖRE KOMŞU BAĞIŞIKLIK KÜMELERİ
  Küme sayısı:  {ks}
  En büyük küme: {km} hücre

{'='*50}
UYARI: Bu rapor eğitim ve araştırma amaçlıdır.
Hastalık teşhisi koymaz, tedavi önerisi sunmaz
ve klinik karar yerine geçmez.
"""


def doku_ozet(yol):
    """Bir doku CSV dosyasının özetini çıkarır."""
    df = pd.read_csv(yol)
    has_img = "goruntu" in df.columns
    if not has_img:
        df["goruntu"] = 0
    toplam_is = 0
    toplam_it = 0
    hucre_say = 0
    goruntu_say = 0
    for gid, alt in df.groupby("goruntu"):
        xy = alt[["x", "y"]].values.astype(float)
        lab = alt["sinif"].values.astype(int)
        if len(lab) < 10:
            continue
        xy = xy + np.random.default_rng(0).normal(0, 1e-6, xy.shape)
        try:
            e, hm = ag_delaunay(xy)
            is_, it_ = tur_maskeleri(e, lab, hm)
            toplam_is += int(is_.sum())
            toplam_it += int(it_.sum())
            hucre_say += len(lab)
            goruntu_say += 1
        except Exception:
            continue
    B = 100 * toplam_is / (toplam_is + toplam_it) if (toplam_is + toplam_it) > 0 else 0
    return {
        "Doku": goster(yol),
        "Görüntü": goruntu_say,
        "Hücre": hucre_say,
        "I–S kenar": toplam_is,
        "I–T kenar": toplam_it,
        "B (%)": round(B, 2),
    }
# ================================================================
# ARAYÜZ
# ================================================================
st.title("🔬 Dokunun Gizli Ağı")
st.caption("Kanser dokusunda hücre mekânsal ilişkilerini analiz eden araştırma aracı | TÜBİTAK 2204-B")
st.warning(UYARI)

dosyalar = sorted(glob.glob("**/*.csv", recursive=True))
secenekler = ["Sentetik örnek"] + (["Gerçek kesit (Lizard/PanNuke)"] if dosyalar else [])
if "aktif" not in st.session_state and dosyalar:
    st.session_state["aktif"] = dosyalar[0]

with st.sidebar:
    st.header("Ayarlar")
    if st.button("🔄 Yenile / Sıfırla"):
        st.cache_data.clear()
        st.session_state.clear()
        st.rerun()
    kaynak = st.radio("Veri kaynağı", secenekler)
    seed = st.number_input("Rastgelelik tohumu", 0, 9999, 42)
    nperm = st.select_slider("Permütasyon sayısı", [200, 500, 1000], 500)
    kare_boyut = st.select_slider("Bölge içi karıştırma kare boyutu (px)",
                                   [32, 64, 128, 256], 64)
    nboot = st.select_slider("Bootstrap sayısı", [500, 1000, 2000], 1000)

    if kaynak == "Sentetik örnek":
        senaryo = st.selectbox("Sentetik senaryo", [
            "Güçlü stromal halka (sentetik)",
            "Kısmi geçitli halka (sentetik)",
            "Negatif kontrol: tam rastgele (sentetik)"])
        n = st.slider("Hücre sayısı", 250, 750, 500, 50)
    else:
        if st.session_state.get("aktif") not in dosyalar:
            st.session_state["aktif"] = dosyalar[0]
        secilen = st.selectbox("Kesit", dosyalar, format_func=goster,
                               index=dosyalar.index(st.session_state["aktif"]))
        st.session_state["aktif"] = secilen

if kaynak == "Sentetik örnek":
    xy, lab = doku_uret(senaryo, n, int(seed))
    doku_adi = senaryo
    st.info("Gösterilen doku **bilgisayarla üretilmiş sentetik örnektir**; gerçek hasta verisi değildir.")
else:
    xy, lab = kesit_yukle(secilen)
    doku_adi = goster(secilen)
    st.info(f"Gerçek veri: **{doku_adi}** (dosya: `{secilen.split('/')[-1]}`).")

sayim = {ISIM[k]: int((lab == k).sum()) for k in (T, I, S)}
st.sidebar.write("Hücre sayıları:", sayim)
if min(sayim.values()) < 20:
    st.error(f"Bir hücre sınıfından 20'den az var; analiz güvenilir olmaz. Sayılar: {sayim}")
    st.stop()

rng = np.random.default_rng(int(seed))
aglar, hm, R_sabit = tum_aglari_kur(xy)
e = aglar["Delaunay Üçgenlemesi"]

# Bölge içi permütasyon (ana test)
obs, null_bolge, mu_b, z_b, p_b = bolge_perm_test(
    e, lab, hm, xy, nperm, rng, kare=kare_boyut)

# Bootstrap GA
_, ga_lo, ga_hi = bootstrap_ga(e, lab, hm, xy, nboot,
                                np.random.default_rng(int(seed)))

if np.isnan(obs):
    st.error("Bu dokuda bağışıklık hücresinin tümör/stroma komşuluğu bulunamadı.")
    st.stop()

kume_s, kume_m = kume_bilgi(e, lab)
is_, it = tur_maskeleri(e, lab, hm)
d1, _ = cKDTree(xy).query(xy, k=2)
nn = float(np.median(d1[:, 1]))

# Metrikler
c1, c2, c3, c4 = st.columns(4)
c1.metric("Bariyer skoru B", f"%{obs:.1f}")
c2.metric("Şans (bölge içi)", f"%{mu_b:.1f}")
c3.metric("Fark", f"{obs-mu_b:+.1f}")
c4.metric("p değeri", f"{p_b:.4f}")

c5, c6, c7, c8 = st.columns(4)
c5.metric("I–S kenarı", int(is_.sum()))
c6.metric("I–T kenarı", int(it.sum()))
c7.metric("Bağışıklık kümeleri", kume_s, help=f"En büyük: {kume_m} hücre")
c8.metric("B %95 GA", f"[{ga_lo:.1f} ; {ga_hi:.1f}]")

# Sekmeler
t1, tv, t2, t3, t4, t5, t5b, t6, t7 = st.tabs([
    "🗺️ Doku Haritası", "📦 Veri Seti ve Kesitler", "🎲 Şans Eşiği Testi",
    "🕸️ Ağ Sistemleri", "🧪 Hata Dayanıklılığı", "📊 PanNuke Sonuçları",
    "🌍 Çoklu Doku", "📋 Hakkında", "🔧 Kendi Verini Analiz Et"])

# ===================== SEKME 1: DOKU HARİTASI =====================
with t1:
    secenek = st.radio("Harita türü:", [
        "🕸️ Ağ haritası", "⚫ Sadece hücre noktaları", "🔷 Voronoi bölgeleri",
        "🌡️ Sınıf yoğunluk haritaları", "📏 Tümöre uzaklık haritası",
        "🚪 Tümöre komşu bağışıklık kümeleri"], horizontal=True)
    if secenek.startswith("🕸️"):
        ag_sec = st.selectbox("Ağ sistemi:", AG_SIRA, key="harita_ag")
        st.pyplot(harita(xy, lab, aglar[ag_sec], hm,
                         f"{ag_sec} | Mavi: bağışıklık–stroma, Kırmızı: bağışıklık–tümör"))
        st.caption("Çizgiler geometrik komşuluğu gösterir. Fiziksel temas veya engelleme kanıtı değildir.")
    elif secenek.startswith("⚫"):
        st.pyplot(nokta_haritasi(xy, lab))
    elif secenek.startswith("🔷"):
        st.pyplot(voronoi_haritasi(xy, lab))
        st.caption("Her hücrenin renkli alanı, o hücreye başka hücrelerden daha yakın olan bölgedir.")
    elif secenek.startswith("🌡️"):
        st.pyplot(yogunluk_haritasi(xy, lab))
    elif secenek.startswith("📏"):
        fig_u, ort_u = uzaklik_haritasi(xy, lab)
        st.pyplot(fig_u)
        st.metric("Ortanca uzaklık (px)", f"{ort_u:.1f}")
    else:
        fig_g, say_g = kume_haritasi(xy, lab, e)
        st.pyplot(fig_g)
        st.metric("Tümöre komşu bağışıklık kümelerindeki hücre", say_g)

# ===================== SEKME 2: VERİ SETİ =====================
with tv:
    st.subheader("Bu veri nereden geliyor?")
    st.markdown("""
**Lizard** (Graham ve ark., 2021) ve **PanNuke** (Gamper ve ark., 2019) açık veri setleridir.

**İşleme adımları:**
1. Kesit H&E ile boyanır, mikroskopla görüntülenir.
2. Her hücre için **merkez (x, y)** ve **hücre türü** hazır verilir.
3. Türler **3 gruba** indirilir.
4. Noktalar 6 farklı ağ sistemine bağlanır.
5. Bariyer skoru **B** hesaplanır, bölge içi şans testiyle sınanır.
""")
    st.subheader("Hücre türleri → 3 grup")
    st.dataframe(pd.DataFrame({
        "Kaynak hücre türü": ["Neoplastic/Epitel", "Inflammatory/İmmün", "Connective/Bağ dokusu"],
        "Sitedeki grup": ["Tümör/epitel", "Bağışıklık", "Stroma"],
        "Renk": ["Mor", "Yeşil", "Turuncu"],
    }), use_container_width=True, hide_index=True)
    if dosyalar:
        st.subheader("Tüm kesitler")
        tablo = tum_kesitler(tuple(dosyalar))
        st.dataframe(tablo, use_container_width=True, hide_index=True)
        st.subheader("Kesidi tek tek incele")
        inc = st.selectbox("İncelenecek kesit:", dosyalar, format_func=goster, key="incelenen")
        xy_i, lab_i = kesit_yukle(inc)
        sayim_i = {ISIM[k]: int((lab_i == k).sum()) for k in (T, I, S)}
        toplam_i = len(lab_i)
        if st.button(f"📌 Bu kesidi analize al: {goster(inc)}"):
            st.session_state["aktif"] = inc
            st.rerun()
        ga, gb = st.columns(2)
        with ga:
            st.pyplot(cubuk_grafik(sayim_i, toplam_i))
        with gb:
            st.pyplot(nokta_haritasi(xy_i, lab_i))

# ===================== SEKME 3: ŞANS EŞİĞİ =====================
with t2:
    st.subheader("İki farklı şans testi karşılaştırması")
    st.markdown(f"""
**Bölge içi karıştırma** ({kare_boyut}×{kare_boyut} px): Etiketler yalnızca kendi karelerinde
karıştırılır. Hücrelerin kümelenmesi korunur. **Daha sert referanstır.**
""")
    fig, ax = plt.subplots(figsize=(7, 4))
    if len(null_bolge) > 0:
        ax.hist(null_bolge, bins=30, color="#2980b9", alpha=0.7, label="Bölge içi karıştırma")
    ax.axvline(obs, color="#c0392b", lw=2, label=f"Gerçek B = %{obs:.1f}")
    ax.axvline(mu_b, color="k", ls="--", label=f"Şans ort. = %{mu_b:.1f}")
    ax.set_xlabel("B (%)")
    ax.set_ylabel("Sıklık")
    ax.legend()
    st.pyplot(fig)

    with st.expander("Görüntü geneli karıştırma ile karşılaştır"):
        r_g = np.random.default_rng(int(seed))
        obs_g, mu_g, z_g = global_perm_test(e, lab, hm, nperm, r_g)
        st.write(f"**Görüntü geneli:** Fark = {obs_g - mu_g:+.1f} puan, Z = {z_g:.2f}")
        st.write(f"**Bölge içi:** Fark = {obs - mu_b:+.1f} puan, Z = {z_b:.2f}")
        st.caption("Görüntü geneli karıştırma, hücrelerin kümelenmesini yok eder. "
                   "Bu yüzden yalancı fark üretebilir. Bölge içi test daha güvenilirdir.")

# ===================== SEKME 4: AĞ SİSTEMLERİ =====================
with t3:
    st.write("Aynı doku **6 farklı ağ sistemiyle** ölçülür.")
    satir = []
    for ad in AG_SIRA:
        e_ag = aglar[ad]
        if ad == "Delaunay Üçgenlemesi":
            b_ag, mu_ag, z_ag, p_ag = obs, mu_b, z_b, p_b
        else:
            r_ag = np.random.default_rng(int(seed))
            b_ag, _, mu_ag, z_ag, p_ag = bolge_perm_test(
                e_ag, lab, hm, xy, nperm, r_ag, kare=kare_boyut)
        ort_komsu = 2.0 * len(e_ag) / len(xy)
        satir.append({
            "Ağ sistemi": ad, "Kenar sayısı": len(e_ag),
            "Ort. komşu": round(ort_komsu, 2),
            "B (%)": round(b_ag, 1) if not np.isnan(b_ag) else None,
            "Şans (%)": round(mu_ag, 1) if not np.isnan(mu_ag) else None,
            "Fark": round(b_ag - mu_ag, 2) if not (np.isnan(b_ag) or np.isnan(mu_ag)) else None,
            "Z": round(z_ag, 2) if not np.isnan(z_ag) else None,
            "p": round(p_ag, 4) if not np.isnan(p_ag) else None,
        })
    st.dataframe(pd.DataFrame(satir), use_container_width=True)

    st.subheader("İki ağ sistemini yan yana gör")
    secilen_ag = st.selectbox("Delaunay ile karşılaştır:",
                               [a for a in AG_SIRA if a != "Delaunay Üçgenlemesi"])
    st.info(f"**{secilen_ag}:** {AG_ACIKLAMA[secilen_ag]}")
    ca, cb = st.columns(2)
    with ca:
        st.pyplot(harita(xy, lab, e, hm, "Delaunay Üçgenlemesi"))
    with cb:
        st.pyplot(harita(xy, lab, aglar[secilen_ag], hm, secilen_ag))

# ===================== SEKME 5: HATA DAYANIKLILIĞI =====================
with t4:
    st.write("Veri bilerek bozulur; bariyer skorunun korunup korunmadığına bakılır.")
    if st.button("Dayanıklılık testini çalıştır"):
        with st.spinner("Hesaplanıyor..."):
            r2 = np.random.default_rng(int(seed))
            ed = [0, 5, 10, 15, 20, 25]
            kd = [0, 0.1, 0.2, 0.3, 0.5]
            o1, s1 = stres(xy, lab, ed, "etiket", 10, r2, nn)
            o2, s2 = stres(xy, lab, kd, "konum", 10, r2, nn)
        fa, fb = st.columns(2)
        for col, x, o, s, ad, xl in (
            (fa, ed, o1, s1, "Etiket hatası", "Yanlış etiket oranı (%)"),
            (fb, kd, o2, s2, "Konum hatası", "Konum kayması (nn katı)")):
            f, ax = plt.subplots(figsize=(5, 3.6))
            ax.errorbar(x, o, yerr=s, marker="o", capsize=3, color="#c0392b",
                         label="B (ort ± SS)")
            ax.axhline(mu_b, color="k", ls="--", label="Şans düzeyi (bölge içi)")
            ax.set_title(ad)
            ax.set_xlabel(xl)
            ax.set_ylabel("B (%)")
            ax.legend(fontsize=8)
            col.pyplot(f)

# ===================== SEKME 6: PANNUKE SONUÇLARI =====================
with t5:
    st.subheader("PanNuke Colon Veri Seti — Üç Fold Sonuçları")
    st.markdown("""
Bu tablolar, aynı analiz aracının **PanNuke** açık veri setinde üç ayrı veri parçasında
(fold 1, 2, 3) çalıştırılmasıyla elde edilen sonuçları gösterir.
""")
    st.markdown("#### Bölge içi karıştırma testi (64×64 px)")
    st.dataframe(PANNUKE_SONUCLAR, use_container_width=True, hide_index=True)
    st.markdown("#### Ana bulgu")
    st.markdown("""
| | Fold 1 | Fold 2 | Fold 3 |
|---|---|---|---|
| **N (hücre)** | 7.080 | 6.956 | 6.859 |
| **Bölge içi fark** | −0,1 ile +0,3 | +1,0 ile +2,7 | −0,5 ile +0,9 |
| **Anlamlılık (p<0,05)** | 0/6 ağ | 6/6 ağ | 1/6 ağ |

**Sonuç:** Görüntü geneli karıştırma testi 4–5 puanlık yalancı fark üretir.
Bölge içi test bu farkı ortadan kaldırır. Fark yönü ve büyüklüğü veri parçasına göre değişir.
""")
    st.caption("PanNuke lisansı: CC BY-NC-SA 4.0.")

# ===================== SEKME 7: ÇOKLU DOKU =====================
with t5b:
    st.subheader("🌍 Çoklu Doku Karşılaştırması")
    st.markdown("""
Aynı analiz farklı kanser türlerinde ne gösteriyor?
Her doku için Delaunay ağı kurulur, bağışıklık–stroma payı (B) hesaplanır.
Her görüntü ayrı analiz edilir, kenar sayıları havuzlanır.
""")
    pannuke_dosyalar = [f for f in dosyalar if "pannuke" in f.lower()]
    if not pannuke_dosyalar:
        st.info("PanNuke CSV dosyaları bulunamadı. "
                "`pannuke_colon.csv`, `pannuke_breast.csv` gibi dosyaları "
                "GitHub repo kök dizinine yükleyin.")
    else:
        with st.spinner("Dokular analiz ediliyor..."):
            sonuclar = [doku_ozet(f) for f in pannuke_dosyalar]
        df_cok = pd.DataFrame(sonuclar)
        st.dataframe(df_cok, use_container_width=True, hide_index=True)

        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(df_cok["Doku"], df_cok["B (%)"], color="#2980b9")
        for bar, val in zip(bars, df_cok["B (%)"]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"%{val:.1f}", ha="center", va="bottom", fontsize=10)
        ax.set_ylabel("B (%) — bağışıklık–stroma payı")
        ax.set_title("Kanser türüne göre B karşılaştırması (Delaunay ağı)")
        plt.xticks(rotation=45, ha="right")
        st.pyplot(fig)

        fig2, ax2 = plt.subplots(figsize=(10, 5))
        bars2 = ax2.bar(df_cok["Doku"], df_cok["Hücre"], color="#27ae60")
        for bar, val in zip(bars2, df_cok["Hücre"]):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                     str(val), ha="center", va="bottom", fontsize=9)
        ax2.set_ylabel("Hücre sayısı")
        ax2.set_title("Her dokudaki hücre sayısı")
        plt.xticks(rotation=45, ha="right")
        st.pyplot(fig2)

        st.caption("""
B değeri yüksek = bağışıklık hücreleri stroma ile daha fazla komşu.
B değeri düşük = bağışıklık hücreleri tümör ile daha fazla komşu.
Bu karşılaştırma yalnızca Delaunay ağıyla yapılmıştır.
Tam analiz (altı ağ + bölge içi test) için tek dokuyu seçip ana sekmelerde çalıştırın.
""")

# ===================== SEKME 8: HAKKINDA =====================
with t6:
    st.markdown("""
**Veri:** PanNuke (Gamper ve ark., 2019), Lizard (Graham ve ark., 2021).
**Ölçü:** B = I–S kenarları / (I–S + I–T kenarları) × 100.
**Test:** Bölge içi permütasyon (etiketler 64×64 px karelerin içinde karıştırılır).
**Bootstrap:** Uzamsal blok bootstrap ile %95 güven aralığı.
**Ağ sistemleri:** Delaunay, Gabriel, RNG, MST, k-NN (k=6), Sabit yarıçap.

**Sınırlılıklar:**
- Epitel "tümör adayı" olarak alınmıştır; kanserli olduğu doğrulanmamıştır.
- Komşuluk geometriktir; fiziksel temas veya engelleme kanıtı değildir.
- Hücre etiketleri hazır alınmıştır; H&E'de CD8 veya CAF kimliği ayrılamaz.
- Nedensellik iddiası yoktur; tanı ve tedavi amacı yoktur.
- Basit (görüntü geneli) karıştırma testi yanıltıcı olabilir.
""")
    st.caption(UYARI)

# ===================== SEKME 9: KENDİ VERİNİ ANALİZ ET =====================
with t7:
    st.header("🔧 Komşuluk Analiz Aracı — Kendi Verini Analiz Et")
    st.markdown("""
CSV dosyanızı yükleyin. Dosyada üç sütun olmalı:
- **x**: hücre merkezinin x koordinatı
- **y**: hücre merkezinin y koordinatı
- **sinif**: hücre sınıfı (sayı ya da metin)

⚠️ **Gizlilik:** Dosyanız tarayıcınızda işlenir, sunucuda saklanmaz.
Kişisel veya hasta verisi yüklemeyin. Yalnızca anonim araştırma verisi kullanın.
""")
    uploaded = st.file_uploader("CSV dosyası seç", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
        except Exception as ex:
            st.error(f"CSV okunamadı: {ex}")
            st.stop()

        st.subheader("Veri önizleme")
        st.dataframe(df.head(10), use_container_width=True)

        cols = list(df.columns)
        st.subheader("Sütun eşleme")
        x_col = st.selectbox("x sütunu", cols, index=0)
        y_col = st.selectbox("y sütunu", cols, index=min(1, len(cols)-1))
        class_col = st.selectbox("Sınıf sütunu", cols, index=min(2, len(cols)-1))

        uniq = sorted(df[class_col].dropna().unique().tolist())
        st.subheader("Sınıf eşleme")
        st.write(f"Verideki sınıf değerleri: {uniq}")
        if len(uniq) < 3:
            st.warning("En az 3 farklı sınıf gerekli.")
            st.stop()

        t_sec = st.selectbox("Tümör/epitel sınıfı", uniq, key="t_map")
        kalan1 = [u for u in uniq if u != t_sec]
        i_sec = st.selectbox("Bağışıklık sınıfı", kalan1, key="i_map")
        kalan2 = [u for u in uniq if u not in [t_sec, i_sec]]
        s_sec = st.selectbox("Stroma sınıfı", kalan2, key="s_map")

        kare_u = st.select_slider("Bölge içi kare boyutu (px)",
                                   [32, 64, 128, 256], 64, key="kare_u")
        nperm_u = st.select_slider("Permütasyon sayısı",
                                    [200, 500, 1000], 500, key="nperm_u")

        if st.button("🚀 Analiz Et", type="primary"):
            xy_u = df[[x_col, y_col]].values.astype(float)
            lab_u = np.where(df[class_col] == t_sec, T,
                    np.where(df[class_col] == i_sec, I,
                    np.where(df[class_col] == s_sec, S, 0))).astype(int)

            valid = lab_u > 0
            xy_u = xy_u[valid]
            lab_u = lab_u[valid]

            if len(lab_u) < 30:
                st.error("Çok az hücre var (30'dan az).")
                st.stop()

            sayim_u = {ISIM[k]: int((lab_u == k).sum()) for k in (T, I, S)}
            if min(sayim_u.values()) < 20:
                st.warning(f"Bir sınıfta 20'den az hücre var: {sayim_u}")

            xy_u = xy_u + np.random.default_rng(0).normal(0, 1e-6, xy_u.shape)
            rng_u = np.random.default_rng(42)

            with st.spinner("Ağlar kuruluyor..."):
                aglar_u, hm_u, R_u = tum_aglari_kur(xy_u)
                e_u = aglar_u["Delaunay Üçgenlemesi"]

            with st.spinner("Bölge içi şans testi..."):
                obs_u, null_u, mu_u, z_u, p_u = bolge_perm_test(
                    e_u, lab_u, hm_u, xy_u, nperm_u, rng_u, kare=kare_u)

            with st.spinner("Bootstrap güven aralığı..."):
                _, lo_u, hi_u = bootstrap_ga(e_u, lab_u, hm_u, xy_u, 500,
                                              np.random.default_rng(42))

            if np.isnan(obs_u):
                st.error("I–S veya I–T kenarı bulunamadı.")
                st.stop()

            is_u, it_u = tur_maskeleri(e_u, lab_u, hm_u)
            ks_u, km_u = kume_bilgi(e_u, lab_u)

            st.subheader("Sonuçlar")
            r1, r2_, r3, r4 = st.columns(4)
            r1.metric("Bariyer skoru B", f"%{obs_u:.1f}")
            r2_.metric("Şans (bölge içi)", f"%{mu_u:.1f}")
            r3.metric("Fark", f"{obs_u-mu_u:+.1f}")
            r4.metric("p değeri", f"{p_u:.4f}")

            r5, r6, r7, r8 = st.columns(4)
            r5.metric("I–S kenarı", int(is_u.sum()))
            r6.metric("I–T kenarı", int(it_u.sum()))
            r7.metric("Bağışıklık kümeleri", ks_u)
            r8.metric("B %95 GA", f"[{lo_u:.1f} ; {hi_u:.1f}]")

            st.subheader("Altı ağ karşılaştırması")
            satir_u = []
            for ad in AG_SIRA:
                e_ag = aglar_u[ad]
                if ad == "Delaunay Üçgenlemesi":
                    b_a, mu_a, z_a, p_a = obs_u, mu_u, z_u, p_u
                else:
                    r_a = np.random.default_rng(42)
                    b_a, _, mu_a, z_a, p_a = bolge_perm_test(
                        e_ag, lab_u, hm_u, xy_u, nperm_u, r_a, kare=kare_u)
                satir_u.append({
                    "Ağ": ad, "Kenar": len(e_ag),
                    "B (%)": round(b_a, 1) if not np.isnan(b_a) else None,
                    "Şans (%)": round(mu_a, 1) if not np.isnan(mu_a) else None,
                    "Fark": round(b_a-mu_a, 2) if not (np.isnan(b_a) or np.isnan(mu_a)) else None,
                    "p": round(p_a, 4) if not np.isnan(p_a) else None,
                })
            st.dataframe(pd.DataFrame(satir_u), use_container_width=True)

            g1, g2 = st.columns(2)
            with g1:
                st.pyplot(nokta_haritasi(xy_u, lab_u))
            with g2:
                st.pyplot(harita(xy_u, lab_u, e_u, hm_u, "Delaunay ağı"))

            st.subheader("Rapor indir")
            rapor = rapor_uret(xy_u, lab_u, e_u, hm_u, obs_u, mu_u, z_u, p_u,
                               lo_u, hi_u, R_u, uploaded.name)
            st.download_button("📄 TXT raporu indir", rapor,
                               file_name="analiz_raporu.txt", mime="text/plain")

            csv_buf = io.StringIO()
            pd.DataFrame(satir_u).to_csv(csv_buf, index=False)
            st.download_button("📊 CSV tablosu indir", csv_buf.getvalue(),
                               file_name="analiz_tablosu.csv", mime="text/csv")

        st.caption(UYARI)
