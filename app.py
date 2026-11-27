import glob
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

st.set_page_config(page_title="Dokunun Gizli Ağı | TÜBİTAK 2204-B", layout="wide")

T, I, S = 1, 2, 3
ISIM = {T: "Tümör/epitel adayı", I: "Bağışıklık", S: "Stroma"}
RENK = {T: "#8e44ad", I: "#27ae60", S: "#e67e22"}
UYARI = ("Bu site eğitim ve araştırma amaçlıdır. Hastalık teşhisi koymaz, "
         "tedavi önerisi sunmaz ve klinik karar yerine geçmez.")


# ---------------- Veri ----------------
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


# ---------------- Ağ ve ölçüler ----------------
def ag_kur(xy, yontem="D", r=60.0):
    tri = Delaunay(xy)
    hm = np.zeros(len(xy), bool)
    hm[np.unique(tri.convex_hull)] = True
    if yontem == "D":
        s = tri.simplices
        e = np.vstack([s[:, [0, 1]], s[:, [1, 2]], s[:, [0, 2]]])
        e = np.unique(np.sort(e, axis=1), axis=0)
    else:
        p = cKDTree(xy).query_pairs(r, output_type="ndarray")
        e = np.sort(p, axis=1) if len(p) else np.zeros((0, 2), int)
    return e, hm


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
    null = np.array([bariyer(e, rng.permutation(lab), hm) for _ in range(n)])
    null = null[~np.isnan(null)]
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


def harita(xy, lab, e, hm):
    fig, ax = plt.subplots(figsize=(7, 7))
    is_, it = tur_maskeleri(e, lab, hm)
    for m, c in ((is_, "#2980b9"), (it, "#c0392b")):
        seg = np.stack([xy[e[m, 0]], xy[e[m, 1]]], axis=1)
        ax.add_collection(LineCollection(seg, colors=c, linewidths=0.8, alpha=0.7))
    for k in (T, I, S):
        ax.scatter(xy[lab == k, 0], xy[lab == k, 1], s=12, c=RENK[k], label=ISIM[k])
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Mavi: bağışıklık–stroma | Kırmızı: bağışıklık–tümör komşuluğu")
    return fig


def stres(xy, lab, duzeyler, tur, tekrar, rng, nn):
    ort, sap = [], []
    if tur == "etiket":
        e, hm = ag_kur(xy)
    for s in duzeyler:
        v = []
        for _ in range(tekrar):
            if tur == "konum":
                e, hm = ag_kur(xy + rng.normal(0, s * nn, xy.shape))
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
st.caption("Tümör–bağışıklık sınırındaki stromal bariyer ölçümünün ağ modeline ve "
           "hatalara karşı güvenilirliği | TÜBİTAK 2204-B")
st.warning(UYARI)

dosyalar = sorted(glob.glob("**/*.csv", recursive=True))
secenekler = ["Sentetik örnek"] + (["Gerçek kesit (Lizard)"] if dosyalar else [])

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
        secilen = st.selectbox("Kesit", dosyalar)

if kaynak == "Sentetik örnek":
    xy, lab = doku_uret(senaryo, n, int(seed))
    st.info("Gösterilen doku **bilgisayarla üretilmiş sentetik örnektir**; gerçek hasta verisi değildir.")
else:
    df = pd.read_csv(secilen)
    xy = df[["x", "y"]].values.astype(float)
    xy = xy + np.random.default_rng(0).normal(0, 1e-6, xy.shape)
    lab = df["sinif"].values.astype(int)
    st.info(f"Gerçek veri: `{secilen}` (Lizard veri setinden bir kesit). "
            "Sınıf eşlemesi: epitel → 'tümör/epitel adayı'. Epitel hücresi kanserli demek değildir.")

if min((lab == k).sum() for k in (T, I, S)) < 20:
    st.error("Bu dokuda bir hücre sınıfından 20'den az var; analiz güvenilir olmaz.")
    st.stop()

rng = np.random.default_rng(int(seed))
e, hm = ag_kur(xy)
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

t1, t2, t3, t4, t5 = st.tabs(["🗺️ Doku Haritası", "🎲 Şans Eşiği Testi",
                              "🕸️ Ağ Karşılaştırması", "🧪 Hata Dayanıklılığı", "📋 Hakkında"])

with t1:
    st.pyplot(harita(xy, lab, e, hm))
    st.caption("Çizgiler geometrik komşuluğu gösterir. Fiziksel temas, engelleme veya sızma kanıtı değildir.")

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
    st.write("Aynı doku, farklı ağ modelleriyle ölçülür. **KK** = hücrelerin ortanca en yakın komşu uzaklığı.")
    satir = []
    modeller = [("Delaunay", "D", 0)] + [(f"Mesafe ağı r = {k}×KK", "M", k) for k in (1.5, 2, 3, 4)]
    for ad, yo, k in modeller:
        e2, hm2 = ag_kur(xy, yo, k * nn)
        yalniz = 100 * np.mean(np.bincount(e2.ravel(), minlength=len(xy)) == 0) if len(e2) else 100
        satir.append({"Ağ modeli": ad, "Kenar sayısı": len(e2),
                      "Bağlantısız hücre %": round(yalniz, 1),
                      "Bariyer skoru B (%)": round(bariyer(e2, lab, hm2), 1)})
    tablo = pd.DataFrame(satir)
    st.dataframe(tablo, use_container_width=True)
    st.write("Delaunay her hücreyi bağlar (matematiksel özelliği). Asıl soru: **B değeri ağ modeline göre ne kadar değişiyor?**")

with t4:
    st.write("Veri bilerek bozulur; bariyer skorunun ne kadar korunduğuna bakılır (her düzeyde 10 tekrar).")
    if st.button("Dayanıklılık testini çalıştır"):
        with st.spinner("Hesaplanıyor..."):
            r2 = np.random.default_rng(int(seed))
            ed = [0, 5, 10, 15, 20, 25]
            kd = [0, 0.1, 0.2, 0.3, 0.5]
            o1, s1 = stres(xy, lab, ed, "etiket", 10, r2, nn)
            o2, s2 = stres(xy, lab, kd, "konum", 10, r2, nn)
        fa, fb = st.columns(2)
        for col, x, o, s, ad, xl in ((fa, ed, o1, s1, "Etiket hatası", "Yanlış etiket oranı (%)"),
                                     (fb, kd, o2, s2, "Konum hatası", "Konum kayması (KK katı)")):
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
        st.caption("Eğri şans çizgisine yaklaşıyorsa ölçüm hataya duyarlıdır.")

with t5:
    st.markdown("""
**Ölçü:** B = bağışıklık–stroma kenarları / (bağışıklık–stroma + bağışıklık–tümör kenarları).  
**Test:** Konumlar sabit, etiketler karıştırılır (permütasyon). Kenar etkisi için dış sınırdaki hücreler hariç tutulur.  
**Sınırlılıklar:**
- Sentetik dokular tasarım gereği belirli bir düzene sahiptir; sonuçları doğrulama değil, yöntemin gösterimidir.
- Gerçek kesitlerde epitel hücresi "tümör adayı" olarak alınmıştır; kanserli olduğu doğrulanmamıştır.
- Komşuluk geometriktir; gerçek hücre teması veya sızma kanıtı değildir.
- H&E görüntüsünde CD8 veya CAF kimliği ayrılamaz.
- Nedensellik iddiası yoktur; tanı ve tedavi amacı yoktur.
""")
    st.caption(UYARI)
