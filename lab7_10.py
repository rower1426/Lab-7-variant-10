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


print(np.allclose(np.fft.fft(signal_rec), dft_matrix(signal_rec)))
print(np.allclose(np.fft.fft(signal_rec), fft_recursive(signal_rec)))

signal_complex = fft_recursive(signal_rec)
M_values = np.arange(1, signal_complex.size // 2 + 1)
mrse = np.array([np.sqrt(np.mean((signal_rec - idft_approx(signal_complex, M)) ** 2)) for M in M_values])
M_opt = M_values[mrse <= mrse_var_10][0]
print(f'Optimal harmonic number is {M_opt}')

N = 1024
rng = np.random.default_rng(seed = 10)
gauss_noise = rng.normal(0, 0.15, N)
time_moments = np.linspace(0, T, N, endpoint=False)
signal = 5.0 * np.exp(-2.5 * time_moments) * np.cos(20 * np.pi * time_moments) + gauss_noise
time_dft = timeit.timeit(lambda: dft_matrix(signal), number=100) / 100
time_fft = timeit.timeit(lambda: fft_recursive(signal), number=100) / 100
speedup = time_dft / time_fft

print(f'DFT algorithm takes {time_dft} seconds and FFT takes {time_fft} seconds to calculate for N = {1024}')
print(f'FFT is {speedup:.2f} times faster')




