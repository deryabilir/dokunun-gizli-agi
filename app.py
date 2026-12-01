import glob
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree

st.set_page_config(page_title="Dokunun Gizli Ağı | TÜBİTAK 2204-B", layout="wide")

T, I, S = 1, 2, 3
ISIM = {T: "Tümör/epitel adayı", I: "Bağışıklık", S: "Stroma"}
RENK = {T: "#8e44ad", I: "#27ae60", S: "#e67e22"}
UYARI = ("Bu site eğitim ve araştırma amaçlıdır. Hastalık teşhisi koymaz, "
         "tedavi önerisi sunmaz ve klinik karar yerine geçmez.")

KAYNAK_ADI = {"consep": "CoNSeP", "crag": "CRAG", "dpath": "DigestPath",
              "glas": "GlaS", "pannuke": "PanNuke", "tcga": "TCGA"}

AG_ACIKLAMA = {
    "Gabriel Grafı": "İki hücreyi çap kabul eden çemberin içinde başka hücre yoksa bağlar.",
    "Göreli Komşuluk (RNG)": "Üçüncü bir hücre ikisine de daha yakın değilse bağlar; Gabriel'in sade halidir.",
    "En Kısa Örten Ağaç (MST)": "Tüm hücreleri döngüsüz, en kısa toplam mesafeyle bağlayan omurga ağdır.",
    "k-En Yakın Komşu (k=6)": "Her hücreyi en yakın 6 komşusuna bağlar.",
}


def goster(yol):
    ad = yol.split("/")[-1].replace(".csv", "")
    parca = ad.split("_")
    if len(parca) == 2 and parca[0] in KAYNAK_ADI:
        return f"Lizard-{KAYNAK_ADI[parca[0]]}-{parca[1]}"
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
            "Sitedeki ad": goster(y),
            "Dosya": y.split("/")[-1],
            "Toplam": len(s),
            "Tümör/epitel adayı": c[0],
            "Bağışıklık": c[1],
            "Stroma": c[2],
            "Uygun": "✓" if min(c) >= 20 else "✗",
        })
    return pd.DataFrame(satir)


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
    mid = 0.5 * (xy[e_del[:, 0]] + xy[e_del[:, 1]])
    d_del = np.linalg.norm(xy[e_del[:, 0]] - xy[e_del[:, 1]], axis=1)
    rad = 0.5 * d_del
    keep_gg = []
    for (u, v), m, r in zip(e_del, mid, rad):
        pts = tree.query_ball_point(m, r * (1.0 + 1e-9))
        keep_gg.append(all(p == u or p == v for p in pts))
    e_gg = e_del[np.array(keep_gg, dtype=bool)]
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
    n_pts = len(xy)
    g_sp = coo_matrix((np.maximum(d_del, 1e-9), (e_del[:, 0], e_del[:, 1])), shape=(n_pts, n_pts))
    mst = minimum_spanning_tree(g_sp)
    r_idx, c_idx = mst.nonzero()
    e_mst = np.unique(np.sort(np.column_stack([r_idx, c_idx]), axis=1), axis=0)
    k_komsu = min(6, n_pts - 1)
    _, idx = tree.query(xy, k=k_komsu + 1)
    kaynak = np.repeat(np.arange(n_pts), k_komsu)
    hedef = idx[:, 1:].ravel()
    e_knn = np.unique(np.sort(np.column_stack([kaynak, hedef]), axis=1), axis=0)
    e_knn = e_knn[e_knn[:, 0] != e_knn[:, 1]]
    return {
        "Delaunay Üçgenlemesi": e_del,
        "Gabriel Grafı": e_gg,
        "Göreli Komşuluk (RNG)": e_rng,
        "En Kısa Örten Ağaç (MST)": e_mst,
        "k-En Yakın Komşu (k=6)": e_knn,
    }, hm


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


def perm_test(e, lab, hm, n, rng):
    obs = bariyer(e, lab, hm)
    if len(e) == 0 or np.isnan(obs):
        return np.nan, np.array([]), np.nan, np.nan, np.nan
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
        return obs, null, np.nan, np.nan, np.nan
    mu, sd = null.mean(), null.std()
    z = (obs - mu) / sd if sd > 0 else np.nan
    p = (np.sum(np.abs(null - mu) >= abs(obs - mu)) + 1) / (len(null) + 1)
    return obs, null, mu, z, p


def gecit(e, lab):
    a, b = e[:, 0], e[:, 1]
    n = len(lab)
    ii = (lab[a] == I) & (lab[b] == I)
    g = coo_matrix((np.ones(ii.sum()), (a[ii], b[ii])), shape=(n, n))
    _, cl = connected_components(g, directed=False)
    boyut = np.bincount(cl)
    temas = np.zeros(n, bool)
    m1 = (lab[a] == I) & (lab[b] == T)
    m2 = (lab[a] == T) & (lab[b] == I)
    temas[a[m1]] = True
    temas[b[m2]] = True
    kume = np.unique(cl[temas])
    kume = [k for k in kume if boyut[k] >= 2]
    return len(kume), (max(boyut[k] for k in kume) if kume else 0)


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
        ax.text(r.get_x() + r.get_width() / 2, r.get_height(),
                f"{s_}\n(%{100 * s_ / toplam:.0f})", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Hücre sayısı")
    ax.set_ylim(0, max(sayilar) * 1.25)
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
                e, hm = ag_delaunay(xy + rng.normal(0, s * nn, xy.shape))
                v.append(bariyer(e, lab, hm))
            else:
                lab2 = lab.copy()
                k = int(len(lab) * s / 100)
                idx = rng.choice(len(lab), k, replace=False)
                lab2[idx] = (lab[idx] - 1 + rng.integers(1, 3, k)) % 3 + 1
                v.append(bariyer(e, lab2, hm))
        ort.append(np.nanmean(v))
        sap.append(np.nanstd(v))
    return np.array(ort), np.array(sap)


# ---------------- Arayüz ----------------
st.title("🔬 Dokunun Gizli Ağı")
st.caption("Tümör–bağışıklık sınırındaki stromal bariyer ölçümünün farklı ağ sistemlerine ve "
           "hatalara karşı güvenilirliği | TÜBİTAK 2204-B")
st.warning(UYARI)

dosyalar = sorted(glob.glob("**/*.csv", recursive=True))
secenekler = ["Sentetik örnek"] + (["Gerçek kesit (Lizard)"] if dosyalar else [])

if "aktif" not in st.session_state and dosyalar:
    st.session_state["aktif"] = dosyalar[0]

with st.sidebar:
    st.header("Ayarlar")
    kaynak = st.radio("Veri kaynağı", secenekler)
    seed = st.number_input("Rastgelelik tohumu", 0, 9999, 42)
    nperm = st.select_slider("Permütasyon sayısı", [200, 500, 1000], 500)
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
    st.info(f"Gerçek veri: **{doku_adi}** (Lizard; dosya: `{secilen.split('/')[-1]}`). "
            "Sınıf eşlemesi: epitel → 'tümör/epitel adayı'. Epitel hücresi kanserli demek değildir.")

sayim = {ISIM[k]: int((lab == k).sum()) for k in (T, I, S)}
st.sidebar.write("Hücre sayıları:", sayim)
if min(sayim.values()) < 20:
    st.error(f"Bir hücre sınıfından 20'den az var; analiz güvenilir olmaz. Sayılar: {sayim}")
    st.stop()

rng = np.random.default_rng(int(seed))
aglar, hm = tum_aglari_kur(xy)
e = aglar["Delaunay Üçgenlemesi"]
obs, null, mu, z, p = perm_test(e, lab, hm, nperm, rng)
if np.isnan(obs):
    st.error("Bu dokuda bağışıklık hücresinin tümör/stroma komşuluğu bulunamadı.")
    st.stop()
kume_say, kume_max = gecit(e, lab)
is_, it = tur_maskeleri(e, lab, hm)
d1, _ = cKDTree(xy).query(xy, k=2)
nn = float(np.median(d1[:, 1]))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Bariyer skoru B", f"%{obs:.1f}")
c2.metric("Şans beklentisi", f"%{mu:.1f}")
c3.metric("Z skoru", f"{z:.2f}")
c4.metric("p değeri", f"{p:.4f}")
c5, c6, c7 = st.columns(3)
c5.metric("Bağışıklık–stroma kenarı", int(is_.sum()))
c6.metric("Bağışıklık–tümör kenarı", int(it.sum()))
c7.metric("Açık geçit kümesi (≥2 hücre)", kume_say, help=f"En büyük küme: {kume_max} hücre")

t1, tv, t2, t3, t4, t5 = st.tabs(["🗺️ Doku Haritası", "📦 Veri Seti ve Kesitler", "🎲 Şans Eşiği Testi",
                                  "🕸️ Ağ Sistemleri Karşılaştırması", "🧪 Hata Dayanıklılığı", "📋 Hakkında"])

with t1:
    st.pyplot(harita(xy, lab, e, hm, "Mavi: bağışıklık–stroma | Kırmızı: bağışıklık–tümör"))
    st.caption("Çizgiler geometrik komşuluğu gösterir. Fiziksel temas veya engelleme kanıtı değildir.")

with tv:
    st.subheader("Bu veri nereden geliyor?")
    st.markdown("""
**Lizard**, kolon (kalın bağırsak) dokusunun H&E boyalı mikroskop görüntülerinde hücre çekirdeklerinin
konumunu ve türünü içeren açık bir veri setidir (Graham ve ark., 2021). Dosya adındaki ön ek
(CoNSeP, CRAG, DigestPath vb.) kesitin Lizard içindeki alt kaynağını gösterir.

**Veri bu projede şöyle işlenir:**
1. Dokudan alınan kesit H&E ile boyanır ve mikroskopla görüntülenir.
2. Lizard, her hücre çekirdeği için **merkez (x, y)** ve **hücre türünü** hazır verir.
3. Türler **3 gruba** indirilir (aşağıdaki tablo).
4. Noktalar 5 farklı ağ sistemiyle bağlanır, bariyer skoru **B** hesaplanır.
5. Şans testiyle (permütasyon) B'nin rastgelelikten farklı olup olmadığı sınanır.

Bu projede yapay zekâ ile hücre tanıma yapılmadı; Lizard'ın hazır etiketleri kullanıldı.
Etiketler %100 doğru olmayabilir — **Hata Dayanıklılığı** sekmesi tam olarak bunu sınar.
""")

    st.subheader("Hücre türleri 3 gruba nasıl indirildi?")
    st.dataframe(pd.DataFrame({
        "Lizard hücre türü": ["Epitel", "Nötrofil, Lenfosit, Plazma, Eozinofil", "Bağ dokusu (connective)"],
        "Sitedeki grup": ["Tümör/epitel adayı", "Bağışıklık", "Stroma"],
        "Renk": ["Mor", "Yeşil", "Turuncu"],
    }), use_container_width=True, hide_index=True)
    st.caption("Epitel hücresi kanserli demek değildir; bu yüzden grubun adı 'tümör/epitel adayı'dır.")

    if dosyalar:
        st.subheader("Tüm gerçek kesitler")
        tablo = tum_kesitler(tuple(dosyalar))
        st.dataframe(tablo, use_container_width=True, hide_index=True)
        st.caption(f"Toplam {len(dosyalar)} kesit. Analiz için her gruptan en az 20 hücre gerekir.")

        st.subheader("Kesidi tek tek incele")
        st.write("Bir kesit seçince hücre sayıları, çubuk grafik, nokta haritası ve küçük ağ haritası aşağıda görünür. "
                 "**Bu kesidi analize al** düğmesine basınca üstteki ana analiz bu kesite geçer.")
        inc = st.selectbox("İncelenecek kesit:", dosyalar, format_func=goster, key="incelenen")
        xy_i, lab_i = kesit_yukle(inc)
        sayim_i = {ISIM[k]: int((lab_i == k).sum()) for k in (T, I, S)}
        toplam_i = len(lab_i)
        xr, yr = float(np.ptp(xy_i[:, 0])), float(np.ptp(xy_i[:, 1]))

        if st.button(f"📌 Bu kesidi analize al: {goster(inc)}"):
            st.session_state["aktif"] = inc
            st.rerun()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Toplam hücre", toplam_i)
        m2.metric("Boyut (piksel)", f"{xr:.0f} × {yr:.0f}")
        m3.metric("Tümör/epitel adayı", sayim_i[ISIM[T]])
        m4.metric("Bağışıklık / Stroma", f"{sayim_i[ISIM[I]]} / {sayim_i[ISIM[S]]}")

        if min(sayim_i.values()) < 20:
            st.warning("Bu kesit analize uygun değil (bir sınıfta 20'den az hücre). Grafikler yine de gösterilir.")

        ga, gb = st.columns(2)
        with ga:
            st.pyplot(cubuk_grafik(sayim_i, toplam_i))
        with gb:
            st.pyplot(nokta_haritasi(xy_i, lab_i))

        with st.expander("Bu kesitin Delaunay ağ haritasını göster (biraz yavaş olabilir)"):
            if min(sayim_i.values()) >= 20:
                e_i, hm_i = ag_delaunay(xy_i)
                st.pyplot(harita(xy_i, lab_i, e_i, hm_i, f"{goster(inc)} — Delaunay"))
            else:
                st.info("Hücre sayısı az olduğu için ağ haritası güvenilir olmaz.")

with t2:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(null, bins=30, color="#bdc3c7")
    ax.axvline(obs, color="#c0392b", lw=2, label=f"Gerçek B = %{obs:.1f}")
    ax.axvline(mu, color="k", ls="--", label=f"Şans ort. = %{mu:.1f}")
    ax.set_xlabel("B (%) — etiketler karıştırılınca")
    ax.set_ylabel("Sıklık")
    ax.legend()
    st.pyplot(fig)
    st.write("Hücre konumları sabit tutulup sınıf etiketleri rastgele karıştırıldı. "
             "Gerçek değer bu dağılımın dışındaysa, bu dokudaki düzen şansla açıklanamıyor demektir.")

with t3:
    st.write("Aynı doku, **5 farklı gerçek ağ sistemiyle** ölçülür. "
             "İlk dördü matematiksel olarak iç içe geçer: **MST ⊂ RNG ⊂ Gabriel ⊂ Delaunay**.")
    satir = []
    for ad, e_ag in aglar.items():
        if ad == "Delaunay Üçgenlemesi":
            b_ag, mu_ag, z_ag = obs, mu, z
        else:
            r_ag = np.random.default_rng(int(seed))
            b_ag, _, mu_ag, z_ag, _ = perm_test(e_ag, lab, hm, nperm, r_ag)
        ort_komsu = 2.0 * len(e_ag) / len(xy)
        satir.append({
            "Ağ sistemi": ad,
            "Kenar sayısı": len(e_ag),
            "Ort. komşu": round(ort_komsu, 2),
            "B (%)": round(b_ag, 1) if not np.isnan(b_ag) else None,
            "Şans (%)": round(mu_ag, 1) if not np.isnan(mu_ag) else None,
            "Z": round(z_ag, 2) if not np.isnan(z_ag) else None,
        })
    st.dataframe(pd.DataFrame(satir), use_container_width=True)

    st.subheader("İki ağ sistemini yan yana gör")
    secilen_ag = st.selectbox("Delaunay ile karşılaştırılacak ağ sistemini seç:", list(AG_ACIKLAMA.keys()))
    st.info(f"**{secilen_ag}:** {AG_ACIKLAMA[secilen_ag]}")
    ca, cb = st.columns(2)
    with ca:
        st.pyplot(harita(xy, lab, e, hm, "Delaunay Üçgenlemesi"))
    with cb:
        st.pyplot(harita(xy, lab, aglar[secilen_ag], hm, secilen_ag))

with t4:
    st.write("Veri bilerek bozulur; bariyer skorunun korunup korunmadığına bakılır (her düzeyde 10 tekrar).")
    if st.button("Dayanıklılık testini çalıştır"):
        with st.spinner("Hesaplanıyor..."):
            r2 = np.random.default_rng(int(seed))
            ed = [0, 5, 10, 15, 20, 25]
            kd = [0, 0.1, 0.2, 0.3, 0.5]
            o1, s1 = stres(xy, lab, ed, "etiket", 10, r2, nn)
            o2, s2 = stres(xy, lab, kd, "konum", 10, r2, nn)
        fa, fb = st.columns(2)
        for col, x, o, s, ad, xl in ((fa, ed, o1, s1, "Etiket hatası", "Yanlış etiket oranı (%)"),
                                     (fb, kd, o2, s2, "Konum hatası", "Konum kayması (en yakın komşu katı)")):
            f, ax = plt.subplots(figsize=(5, 3.6))
            ax.errorbar(x, o, yerr=s, marker="o", capsize=3, color="#c0392b", label="B (ort ± SS)")
            ax.axhline(mu, color="k", ls="--", label="Şans düzeyi")
            ax.set_title(ad)
            ax.set_xlabel(xl)
            ax.set_ylabel("B (%)")
            ax.legend(fontsize=8)
            col.pyplot(f)
        oran = o1[2] / o1[0] if o1[0] > 0 else np.nan
        st.metric("Kararlılık oranı (%10 etiket hatasında B / hatasız B)", f"{oran:.2f}")

with t5:
    st.markdown("""
**Veri:** Gerçek kesitler Lizard veri setinden (Graham ve ark., 2021). Sentetik dokular sadece yöntemi gösterir.  
**Ölçü:** B = bağışıklık–stroma kenarları / (bağışıklık–stroma + bağışıklık–tümör kenarları).  
**Test:** Konumlar sabit, etiketler karıştırılır (permütasyon). Kenar etkisi için dış sınırdaki hücreler hariç tutulur.  
**Ağ sistemleri:** Delaunay, Gabriel, RNG, MST, k-En Yakın Komşu.  
**Sınırlılıklar:**
- Sentetik dokular tasarım gereği belirli bir düzene sahiptir.
- Gerçek kesitlerde epitel "tümör adayı" olarak alınmıştır; kanserli olduğu doğrulanmamıştır.
- Komşuluk geometriktir; gerçek temas veya engelleme kanıtı değildir.
- Hücre etiketleri Lizard'dan hazır alınmıştır.
- H&E görüntüsünde CD8 veya CAF kimliği ayrılamaz.
- Nedensellik iddiası yoktur; tanı ve tedavi amacı yoktur.
""")
    st.caption(UYARI)
