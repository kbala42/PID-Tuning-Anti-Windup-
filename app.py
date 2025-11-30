import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


st.set_page_config(page_title="SA-3 PID Tuning + Anti-Windup", page_icon="🧯")

st.title("🧯 SA-3 – PID Tuning + Anti-Windup Lab (Oda Isıtma)")
st.write(
    """
Bu laboratuvarda PID denetleyici ile oda ısıtma sistemini kontrol ederken
**tuning (Kp, Ki, Kd ayarları)** ve **anti-windup** etkisini inceleyeceksin.

- PID çıkışını 0–100% aralığına sınırlarken (saturasyon),
- Integral terimin taşmasının (windup) nasıl problem yarattığını,
- Anti-windup ile bu sorunun nasıl hafiflediğini gözlemle.
"""
)

st.markdown("---")


# -----------------------------
# Sistem parametreleri
# -----------------------------
st.subheader("1️⃣ Sistem Parametreleri")

col_sys1, col_sys2, col_sys3 = st.columns(3)

with col_sys1:
    T_ambient = st.slider(
        "Ortam sıcaklığı (°C)",
        min_value=0.0,
        max_value=30.0,
        value=20.0,
        step=1.0,
    )
with col_sys2:
    T_set = st.slider(
        "Hedef sıcaklık / Setpoint (°C)",
        min_value=15.0,
        max_value=30.0,
        value=25.0,
        step=0.5,
    )
with col_sys3:
    tau = st.slider(
        "Sistemin zaman sabiti τ (s)",
        min_value=10.0,
        max_value=200.0,
        value=60.0,
        step=10.0,
    )

k_heat = st.slider(
    "Isıtıcı kazancı (k_heat)",
    min_value=0.1,
    max_value=2.0,
    value=0.5,
    step=0.1,
)

st.write(
    f"Sistem: ortam **{T_ambient:.1f}°C**, hedef **{T_set:.1f}°C**, "
    f"τ = **{tau:.0f} s**, k_heat = **{k_heat:.2f}**"
)


# -----------------------------
# PID parametreleri
# -----------------------------
st.subheader("2️⃣ PID Tuning – Kazançları Ayarla")

col_pid1, col_pid2, col_pid3 = st.columns(3)
with col_pid1:
    Kp = st.slider("Kp", 0.0, 10.0, 3.0, 0.1)
with col_pid2:
    Ki = st.slider("Ki", 0.0, 1.0, 0.2, 0.01)
with col_pid3:
    Kd = st.slider("Kd", 0.0, 2.0, 0.0, 0.1)

st.write(f"PID: **Kp = {Kp:.2f}**, **Ki = {Ki:.2f}**, **Kd = {Kd:.2f}**")

st.caption(
    "Not: Özellikle Ki > 0 iken, saturasyon ve windup etkisini daha iyi görürsün."
)


# -----------------------------
# Anti-windup ayarı
# -----------------------------
st.subheader("3️⃣ Anti-Windup Ayarı")

col_aw1, col_aw2 = st.columns(2)
with col_aw1:
    use_anti_windup = st.checkbox(
        "Anti-windup kullan (integrali saturasyonda sınırla)",
        value=False,
    )
with col_aw2:
    integral_limit = st.slider(
        "Integral sınırı (|I| ≤ ...)",
        min_value=0.0,
        max_value=500.0,
        value=100.0,
        step=10.0,
        help="Anti-windup açıkken integral terimi bu sınırın içinde tutulur.",
    )

st.markdown(
    """
**Windup nedir?**  
Çıkış 0–100% aralığına sıkıştığında, integral terim uzun süre büyümeye devam ederse,
sistem saturasyondan çıkınca aşırı tepki verir (büyük overshoot).  
**Anti-windup**, bu durumun önüne geçmek için integrali sınırlamaya çalışır.
"""
)


# -----------------------------
# Simülasyon ayarları
# -----------------------------
st.subheader("4️⃣ Simülasyon Ayarları")

col_sim1, col_sim2 = st.columns(2)
with col_sim1:
    T_initial = st.slider(
        "Başlangıç sıcaklığı T₀ (°C)",
        0.0,
        30.0,
        18.0,
        0.5,
    )
with col_sim2:
    t_max = st.slider(
        "Toplam süre (s)",
        60.0,
        600.0,
        300.0,
        30.0,
    )

dt = st.slider(
    "Zaman adımı Δt (s)",
    0.1,
    5.0,
    1.0,
    0.1,
)

n_steps = int(t_max / dt) + 1
st.write(
    f"Simülasyon: {t_max:.0f} s, Δt = {dt:.1f} s, adım sayısı ≈ {n_steps}"
)


# -----------------------------
# Simülasyon fonksiyonu (Anti-windup'lu PID)
# -----------------------------
def simulate_pid_aw(
    T_ambient,
    T_set,
    T_initial,
    tau,
    k_heat,
    Kp,
    Ki,
    Kd,
    dt,
    n_steps,
    use_anti_windup=False,
    integral_limit=100.0,
):
    t = np.zeros(n_steps)
    T = np.zeros(n_steps)
    u = np.zeros(n_steps)
    e = np.zeros(n_steps)
    I_hist = np.zeros(n_steps)

    T[0] = T_initial
    error = T_set - T[0]
    e[0] = error
    integral = 0.0
    prev_error = error

    for k in range(n_steps - 1):
        error = T_set - T[k]
        e[k] = error

        # Integral güncelle
        integral += error * dt

        # Anti-windup: integral terimini sınırla
        if use_anti_windup:
            integral = np.clip(integral, -integral_limit, integral_limit)

        # Türev
        derivative = (error - prev_error) / dt

        # PID çıkışı
        u_raw = Kp * error + Ki * integral + Kd * derivative

        # Saturasyon: 0–100%
        u[k] = np.clip(u_raw, 0.0, 100.0)

        # Oda modeli
        dTdt = -(T[k] - T_ambient) / tau + k_heat * (u[k] / 100.0)
        T[k + 1] = T[k] + dTdt * dt
        t[k + 1] = t[k] + dt

        I_hist[k] = integral
        prev_error = error

    # Son adım doldurma
    e[-1] = T_set - T[-1]
    u[-1] = u[-2]
    I_hist[-1] = integral

    return t, T, u, e, I_hist


# Simülasyon çalıştır
t, T, u, e, I_hist = simulate_pid_aw(
    T_ambient,
    T_set,
    T_initial,
    tau,
    k_heat,
    Kp,
    Ki,
    Kd,
    dt,
    n_steps,
    use_anti_windup=use_anti_windup,
    integral_limit=integral_limit,
)


# -----------------------------
# Grafikleri çiz
# -----------------------------
st.markdown("---")
st.subheader("5️⃣ Sıcaklık ve Kontrol Sinyali")

fig1, ax1 = plt.subplots(figsize=(7, 4))
ax1.plot(t, T, label="Oda sıcaklığı T(t)")
ax1.axhline(T_set, linestyle="--", color="gray", label="Setpoint")
ax1.set_xlabel("t (s)")
ax1.set_ylabel("T(t) (°C)")
ax1.set_title("Sıcaklık Zaman Grafiği")
ax1.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
ax1.legend()
st.pyplot(fig1)

fig2, ax2 = plt.subplots(figsize=(7, 3))
ax2.plot(t, u, label="u(t) – Isıtıcı gücü (%)")
ax2.set_xlabel("t (s)")
ax2.set_ylabel("u(t) (%)")
ax2.set_ylim(-5, 105)
ax2.set_title("Kontrol Sinyali (Saturasyonlu)")
ax2.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
ax2.legend()
st.pyplot(fig2)


# -----------------------------
# Integral terimi grafiği
# -----------------------------
st.subheader("6️⃣ Integral Terimi (Windup Etkisi)")

fig3, ax3 = plt.subplots(figsize=(7, 3))
ax3.plot(t, I_hist, label="Integral terimi (∫e dt)")
ax3.set_xlabel("t (s)")
ax3.set_ylabel("Integral")
ax3.set_title("Integral Teriminin Zamanla Değişimi")
ax3.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
ax3.legend()
st.pyplot(fig3)


# -----------------------------
# İlk adımlar için tablo
# -----------------------------
st.subheader("7️⃣ İlk Adımların Tablosu")

max_rows = min(20, n_steps)
df = pd.DataFrame(
    {
        "t (s)": t[:max_rows],
        "T(t) (°C)": T[:max_rows],
        "u(t) (%)": u[:max_rows],
        "Hata e(t)": e[:max_rows],
        "Integral": I_hist[:max_rows],
    }
)

st.dataframe(
    df.style.format(
        {
            "t (s)": "{:.1f}",
            "T(t) (°C)": "{:.2f}",
            "u(t) (%)": "{:.2f}",
            "Hata e(t)": "{:.2f}",
            "Integral": "{:.2f}",
        }
    )
)


# -----------------------------
# Öğretmen kutusu
# -----------------------------
st.markdown("---")
st.info(
    "Bu lab, PID kazançları ve anti-windup kavramını sezgisel olarak göstermek için tasarlanmıştır. "
    "Özellikle çıkışın uzun süre 100% sınırında kaldığı senaryolarda, anti-windup farkı belirginleşir."
)

with st.expander("👩‍🏫 Öğretmen Kutusu – Windup ve Anti-Windup Soruları"):
    st.write(
        """
**Önerilen etkinlikler:**

1. **Ki > 0, Anti-windup KAPALI:**
   - T_set değerini ortam sıcaklığının epey üzerine çek (örn. 20°C → 28°C),
   - Isıtıcı uzun süre 100%’de kalacak şekilde parametre seç,
   - Integral grafiğinin (∫e dt) nasıl büyüdüğünü ve sistem setpoint’e ulaştıktan sonra
     overshoot’ın ne kadar arttığını gözlemleyin.

2. **Aynı senaryoda Anti-windup AÇIK:**
   - Aynı Kp, Ki, Kd parametreleriyle integral sınırını (|I| ≤ …) aktif et,
   - Overshoot ve yerleşme süresini karşılaştır.

3. **Tartışma soruları:**
   - Windup neden özellikle **büyük setpoint adımlarında** daha problemli görünür?
   - Gerçek bir endüstriyel süreçte, windup hangi risklere yol açabilir
     (ürün kalitesi, enerji tüketimi, güvenlik gibi)?
"""
    )

st.caption(
    "SA-3: Bu modül, PID tuning ve anti-windup fikrini lise/üniversite başına uygun, "
    "görsel bir senaryo ile tanıtır."
)
