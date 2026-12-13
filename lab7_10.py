import numpy as np
import matplotlib.pyplot as plt
import timeit

# Глобальні налаштування стилю звіту
plt.rcParams["figure.figsize"] = (12.5, 8.5)
plt.rcParams["font.size"] = 10
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.linestyle"] = ":"
plt.rcParams["grid.alpha"] = 0.7
mrse_var_10 = 0.2

T = 1.0
N = 256
rng = np.random.default_rng(seed = 10)
gauss_noise = rng.normal(0, 0.15, N)
time_moments = np.linspace(0, T, N, endpoint=False)
signal_rec = 5.0 * np.exp(-2.5 * time_moments) * np.cos(20 * np.pi * time_moments) + gauss_noise
np.savez("signal_data.npz", t = time_moments, x = signal_rec)
with np.load("signal_data.npz") as file:
    print(f'time_moments is equal to loaded massive: {np.array_equal(file['t'], time_moments)}')
    print(f'signal is equal to loaded massive: {np.array_equal(file['x'], signal_rec)}')


def dft_matrix(x: np.ndarray) -> np.ndarray:
    """Еталон векторизованого прямого ДПФ без циклів (через Broadcasting)."""

    N = x.size
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(-2j * np.pi * k * n / N)
    return W @ x
def idft_approx(X: np.ndarray, M: int) -> np.ndarray:
    """Відновлення дійсного сигналу за першими M гармоніками."""

    N = X.size
    if M <= N//2 and M >= 1:
        # TODO: 1. Створити нульовий комплексний масив X_trunc такої ж форми, як X
        X_trunc = np.zeros_like(X, dtype=np.complex128)
        # TODO: 2. Перенести постійну складову X[0] та симетричні гармоніки [1:M+1] і [M:]
        X_trunc[0] = X[0]
        X_trunc[1:M+1] = X[1:M+1]
        X_trunc[-M:] = X[-M:]
        # TODO: 3. Виконати обернене перетворення і повернути дійсну частину (np.real)
        n = np.arange(N)
        k = n.reshape((N, 1))
        _W = np.exp(2j * np.pi * k * n / N ) / N
        return np.real(_W @ X_trunc)
    raise ValueError(f"Invalid M: {M}, N: {N}")
def fft_recursive(x: np.ndarray) -> np.ndarray:
    """Рекурсивний алгоритм ШПФ (Кулі — Тьюкі) для N = 2^p."""
    N = x.size
    # TODO: Реалізувати базовий випадок (N <= 1) та рекурсивне розбиття на x[::2] і x[1::2]
    if N <=1:
        return x.astype(np.complex128)

    even = fft_recursive(x[0::2])
    odd = fft_recursive(x[1::2])
    factor = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd
    return np.concatenate([even + factor, even - factor])


def check_and_benchmark(x: np.ndarray, T: float, N_test: int = 1024,
                        repeats: int = 100):
    """Перевірка ДПФ/ШПФ та вимірювання середнього часу виконання."""
    X_ref = np.fft.fft(x)
    dft_ok = np.allclose(dft_matrix(x), X_ref)
    fft_ok = np.allclose(fft_recursive(x), X_ref)

    if N_test < 1 or N_test & (N_test - 1):
        raise ValueError("N_test must be a power of two")
    if repeats < 1:
        raise ValueError("repeats must be positive")

    rng_test = np.random.default_rng(seed=10)
    t_test = np.linspace(0, T, N_test, endpoint=False)
    noise_test = rng_test.normal(0, 0.15, N_test)
    signal_test = 5.0 * np.exp(-2.5 * t_test) * np.cos(20 * np.pi * t_test) + noise_test

    time_dft = timeit.timeit(lambda: dft_matrix(signal_test), number=repeats) / repeats
    time_fft = timeit.timeit(lambda: fft_recursive(signal_test), number=repeats) / repeats
    speedup = time_dft / time_fft

    return dft_ok, fft_ok, time_dft, time_fft, speedup


N_test = 1024 # Перевірка алгоритмів і тест швидкодії без зміни основного N та часу
dft_ok, fft_ok, time_dft, time_fft, speedup = check_and_benchmark(signal_rec, T, N_test)
print(f"DFT matches NumPy FFT: {dft_ok}")
print(f"Recursive FFT matches NumPy FFT: {fft_ok}")
print(f"DFT time (N={N_test}): {time_dft * 1000:.3f} ms")
print(f"FFT time (N={N_test}): {time_fft * 1000:.3f} ms")
print(f"Speedup (DFT / FFT): {speedup:.2f}x")

signal_complex = fft_recursive(signal_rec)
M_values = np.arange(1, signal_complex.size // 2 + 1)
mrse = np.array([np.sqrt(np.mean((signal_rec - idft_approx(signal_complex, M)) ** 2)) for M in M_values])
M_valid = M_values[mrse <= mrse_var_10]
if M_valid.size == 0:
    raise ValueError("No M satisfies the RMSE threshold")
M_opt = M_valid[0]
print(f'Optimal harmonic number is {M_opt}')

M1 = 8
M2 = 15
M1_signal = idft_approx(signal_complex, M1)
M2_signal = idft_approx(signal_complex, M2)
M_opt_signal = idft_approx(signal_complex, M_opt)

# Односторонній амплітудний спектр (від 0 до fs/2)
fs = N / T
frequencies = np.fft.rfftfreq(N, d=T / N)
amplitudes = 2 * np.abs(signal_complex[:N // 2 + 1]) / N
amplitudes[0] /= 2
amplitudes[-1] /= 2  # N парне; fs/2 не має окремої спряженої пари
main_idx = np.argmax(amplitudes[1:]) + 1
main_frequency = frequencies[main_idx]
print(f"Dominant frequency: {main_frequency:.1f} Hz")

# Залишки та густина нормального розподілу
residuals = signal_rec - M_opt_signal
mu = np.mean(residuals)
sigma = np.std(residuals)
x_pdf = np.linspace(residuals.min(), residuals.max(), 300)
y_pdf = np.exp(-(x_pdf - mu)**2 / (2 * sigma**2)) / (sigma * np.sqrt(2 * np.pi))

layout = [['top', 'top'], 
          ['left', 'right_up'], 
          ['left', 'right_down']]
fig, axd = plt.subplot_mosaic(layout, layout = 'constrained') 
fig.suptitle('Fourier analysis of damped beam oscillations | Variant 10', fontweight='bold', fontsize=14)

#Осцилограма
axd['top'].scatter(time_moments, signal_rec, s=5, alpha=0.8, edgecolors='#1E293B', linewidth=0.2, label='Signal recorded (with noise)')
axd['top'].plot(time_moments, M1_signal, linestyle=':', linewidth=1.3, color="#29BA08", label=f'M = {M1} (RMSE = {mrse[M1-1]:.3f} V)') 
axd['top'].plot(time_moments, M2_signal, linestyle='-.', linewidth=1.3, color='#0284C7', label=f'M = {M2} (RMSE = {mrse[M2-1]:.3f} V)')
axd['top'].plot(time_moments, M_opt_signal, linestyle='-', linewidth=1.6, color='#E11D48', label=f'M = {M_opt} (RMSE = {mrse[M_opt-1]:.3f} V)')
axd['top'].set_title('Signal reconstraction')
axd['top'].set_xlabel('Time, s')
axd['top'].set_ylabel('Amplitude, V')
axd['top'].legend(loc='upper right', fontsize=9)

# Амплітудний спектр
axd['left'].bar(frequencies, amplitudes, width=0.8 / T, color='#0D9488',
                edgecolor='#1E293B', linewidth=0.3, label='Amplitude spectrum')
axd['left'].set_title('One-sided amplitude spectrum')
axd['left'].set_xlabel('Frequency, Hz')
axd['left'].set_ylabel('Amplitude, a.u.')
axd['left'].set_xlim(0, fs / 2)
axd['left'].set_ylim(0, amplitudes.max() * 1.3)
axd['left'].annotate(f'f = {main_frequency:.0f} Hz\nA = {amplitudes[main_idx]:.3f}',
                    xy=(main_frequency, amplitudes[main_idx]),
                    xytext=(22, 12), textcoords='offset points',
                    arrowprops=dict(arrowstyle='->', color='#1E293B'), fontsize=9)
benchmark_text = (f'Verification (N = {N})\n'
                  f'DFT vs NumPy: {dft_ok}\n'
                  f'FFT vs NumPy: {fft_ok}\n\n'
                  f'Benchmark (N = {N_test})\n'
                  f'DFT: {time_dft * 1000:.3f} ms\n'
                  f'FFT: {time_fft * 1000:.3f} ms\n'
                  f'Speedup: {speedup:.2f}x')
axd['left'].text(0.97, 0.88, benchmark_text, transform=axd['left'].transAxes,
                ha='right', va='top', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='white', edgecolor='#94A3B8', alpha=0.95))
axd['left'].legend(loc='upper right', fontsize=9)

# Залежність RMSE від кількості гармонік
axd['right_up'].set_yscale('log')
axd['right_up'].plot(M_values, mrse, linestyle='-', color="#9605E4", linewidth=1.5, label='RMSE(M)') 
axd['right_up'].annotate(f'M_opt = {M_opt}\nRMSE = {mrse[M_opt-1]:.3f}',
                         xy=(M_opt, mrse[M_opt-1]), xytext=(20, -30), textcoords='offset points', arrowprops=dict(arrowstyle='->'), fontsize=9)
axd['right_up'].scatter(M_opt, mrse[M_opt-1], s=25, color="#4000FF", alpha=0.9, linewidth=0.9, zorder=5)
axd['right_up'].axhline(y=mrse_var_10, linestyle='--', color='#E11D48', linewidth=1.2, label=f'RMSE threshold = {mrse_var_10:.2f}')
axd['right_up'].set_title('Approximation error')
axd['right_up'].set_xlabel('Number of harmonics, M')
axd['right_up'].set_ylabel('RMSE')
axd['right_up'].legend(loc='lower left', fontsize=9)

# 4. Гістограма залишків із накладеною нормальною густиною
axd['right_down'].hist(residuals, bins=18, density=True, color='#0284C7',
                       alpha=0.6, edgecolor='#1E293B', label='Residuals')
axd['right_down'].plot(x_pdf, y_pdf, color='#E11D48', linewidth=1.5,
                       label=f'Normal PDF (mu={mu:.3f}, sigma={sigma:.3f})')
axd['right_down'].set_title(f'Residual distribution (M_opt = {M_opt})')
axd['right_down'].set_xlabel('Residual, V')
axd['right_down'].set_ylabel('Probability density, 1/V')
axd['right_down'].legend(fontsize=9)

# Збереження графічного звіту перед його відображенням
fig.savefig('fourier_analysis_report.png', dpi=300, bbox_inches='tight')
plt.show()




