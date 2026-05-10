# 📘 Penjelasan Kode — Pertemuan 7: Perceptron & Backpropagation

Dokumen ini menjelaskan setiap blok kode pada 4 file Python di **Pertemuan 7 Praktikum Kecerdasan Buatan**.

---

## 📁 1. `Percepton.py` — Kelas Perceptron

File ini berisi definisi kelas `Perceptron` yang mengimplementasikan algoritma Perceptron untuk klasifikasi biner dengan fungsi aktivasi bipolar.

---

### Blok 1: Import Library

```python
import numpy as np
import matplotlib.pyplot as plt
```

- **`numpy`** → Library untuk operasi matriks dan array numerik. Digunakan untuk kalkulasi dot product, inisialisasi bobot, dll.
- **`matplotlib.pyplot`** → Library untuk membuat grafik/visualisasi. Digunakan untuk menampilkan decision boundary.

---

### Blok 2: Deklarasi Kelas & Konstruktor

```python
class Perceptron:
    def __init__(self, alpha=0.1, epoch=10):
        self.alpha = alpha
        self.epoch = epoch
```

- **`class Perceptron`** → Mendefinisikan kelas Perceptron.
- **`__init__`** → Konstruktor yang menyimpan parameter:
  - `alpha` → **Learning rate** (kecepatan pembelajaran), default `0.1`.
  - `epoch` → **Jumlah iterasi maksimum** pelatihan, default `10`.

---

### Blok 3: Fungsi Weighted Sum (Net Input)

```python
def weighted_sum(self, X):
    return np.dot(X, self.w_[1:]) + self.w_[0]
```

- Menghitung **nilai net input (y_in)** = Σ(xᵢ × wᵢ) + bias.
- `np.dot(X, self.w_[1:])` → Perkalian dot antara input `X` dan bobot `w` (tanpa bias).
- `self.w_[0]` → Nilai **bias** (bobot ke-0).

---

### Blok 4: Fungsi Prediksi (Aktivasi Bipolar)

```python
def predict(self, X):
    return np.where(self.weighted_sum(X) >= 0.0, 1, -1)
```

- Menerapkan **fungsi aktivasi bipolar (step function)**:
  - Jika `y_in ≥ 0` → output = **1**
  - Jika `y_in < 0` → output = **-1**
- `np.where()` berfungsi sebagai conditional array operation.

---

### Blok 5: Fungsi Plot Decision Boundary

```python
def plot_decision_boundary(self, X, t, epoch):
    plt.scatter(X[:, 0], X[:, 1], c=t.ravel(), marker='o',
                edgecolors='k', cmap=plt.cm.RdYlBu)
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    x_vals = np.linspace(x_min, x_max, 100)
    y_vals = -(self.w_[0] + self.w_[1] * x_vals) / self.w_[2]
    plt.plot(x_vals, y_vals, 'b-', label=f'Decision boundary (Epoch {epoch+1})')
    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)
    plt.title(f"Decision Boundary Pada Epoch {epoch+1}")
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.legend()
    plt.show()
```

| Baris | Penjelasan |
|-------|-----------|
| `plt.scatter(...)` | Membuat titik-titik data input pada grafik, warna berdasarkan target (`t`) |
| `x_min, x_max, y_min, y_max` | Menentukan batas tampilan grafik (padding ±1) |
| `x_vals = np.linspace(...)` | Membuat 100 titik di sumbu X untuk menggambar garis |
| `y_vals = -(b + w₁·x) / w₂` | Menghitung koordinat Y garis pemisah dari persamaan linier bobot |
| `plt.plot(...)` | Menggambar garis **decision boundary** berwarna biru |
| `plt.show()` | Menampilkan grafik |

> **Catatan:** Decision boundary dihitung dari persamaan: **w₁·x₁ + w₂·x₂ + b = 0**, sehingga **x₂ = -(b + w₁·x₁) / w₂**.

---

### Blok 6: Fungsi Fit (Pelatihan Perceptron)

#### 6a. Inisialisasi Bobot & File Output

```python
def fit(self, X, t):
    self.w_ = np.zeros(1 + X.shape[1])
    with open("HasilPerceptron.txt", "w") as f:
        f.write("Masalah OR dengan Perceptron\n")
        f.write("----------------------------\n")
        f.write(f"Input :\n{X}\n")
        f.write(f"Target:\n{t}\n")
        f.write(f"Bobot awal : {self.w_[1:]}\n")
        f.write(f"Bias awal : {self.w_[0]}\n")
        f.write(f"Learning rate : {self.alpha}\n")
        f.write(f"Max Epoch : {self.epoch}\n")
```

- `self.w_ = np.zeros(1 + X.shape[1])` → Inisialisasi semua bobot dan bias = **0**. Array berukuran 3: `[bias, w1, w2]`.
- Membuka file `HasilPerceptron.txt` untuk mencatat seluruh proses pelatihan.
- Menuliskan informasi awal (input, target, bobot, bias, learning rate, max epoch).

#### 6b. Loop Epoch & Iterasi Data

```python
        for epoch in range(self.epoch):
            f.write(f"\nEpoch {epoch + 1}/{self.epoch}\n")
            f.write("----------\n")
            error_list = []
            for xi, target in zip(X, t):
                y_pred = self.predict(xi)
                error_val = target - y_pred
                error_list.append(error_val[0])
```

- **Loop luar** → Iterasi per epoch (1 epoch = 1 kali seluruh data diproses).
- **Loop dalam** → Iterasi per data input:
  - `y_pred = self.predict(xi)` → Prediksi output dengan bobot saat ini.
  - `error_val = target - y_pred` → Hitung **error** (selisih target dan prediksi).

#### 6c. Update Bobot (Delta Rule)

```python
                update = self.alpha * error_list[-1]
                self.w_[1:] += update * xi
                self.w_[0] += update
                f.write(f"Input: {xi}, Target: {target}, Predict: {y_pred}, "
                        f"Error: {error_list[-1]}, Bobot: {self.w_[1:]}, "
                        f"Bias: {self.w_[0]}\n")
```

- **Delta Rule**: `Δw = α × error × x`
  - `update = α × error` → Nilai pembaruan.
  - `self.w_[1:] += update * xi` → **Update bobot** w₁ dan w₂.
  - `self.w_[0] += update` → **Update bias**.
- Jika `error = 0`, maka `update = 0` → bobot tidak berubah (sudah benar).

#### 6d. Evaluasi & Kondisi Berhenti

```python
            errors_np = np.array(error_list)
            self.plot_decision_boundary(X, t, epoch)
            f.write(f"Sum Square Error(SSE): {sum(errors_np ** 2)}\n")
            if sum(errors_np ** 2) == 0 or epoch + 1 == self.epoch:
                f.write(f"Pelatihan berhenti pada epoch ke-{epoch + 1} karena ")
                f.write("SSE mencapai target.\n" if epoch + 1 != self.epoch
                        else "max epoch tercapai.\n")
                f.write(f"\nBobot akhir :{self.w_[1:]}\n")
                f.write(f"Bias akhir :{self.w_[0]}")
                break
```

- **SSE (Sum Square Error)** = Σ(error²) → Mengukur total kesalahan prediksi.
- `plot_decision_boundary(...)` → Visualisasi garis pemisah di setiap epoch.
- **Kondisi berhenti:**
  1. **SSE = 0** → Semua data diprediksi benar ✅
  2. **Epoch mencapai maksimum** → Pelatihan dihentikan paksa ⏱️

---

## 📁 2. `Perceptron_or.py` — Pemanggilan Perceptron (Masalah OR)

File ini adalah **script utama** yang memanggil kelas `Perceptron` untuk menyelesaikan masalah gerbang logika **OR** bipolar.

---

### Blok 1: Import Library

```python
import numpy as np
```

- Import `numpy` untuk membuat array input dan target.

---

### Blok 2: Inisialisasi Input dan Target

```python
X = np.array([[1,1], [1,-1], [-1,1], [-1,-1]])
t = np.array([[1], [1], [1], [-1]])
```

- **`X`** → Matriks input 4×2 (4 pasang data, masing-masing 2 fitur):

| x₁ | x₂ | Target (OR) |
|----|-----|-------------|
| 1  | 1   | 1           |
| 1  | -1  | 1           |
| -1 | 1   | 1           |
| -1 | -1  | -1          |

- Representasi menggunakan **bipolar** (`1` dan `-1`) bukan biner (`1` dan `0`).

> **Penting:** Tabel kebenaran OR bipolar: hasilnya `-1` hanya jika **kedua input** bernilai `-1`.

---

### Blok 3: Pemanggilan Model

```python
model = Perceptron(alpha=0.01, epoch=50)
model.fit(X, t)
```

- Membuat objek `Perceptron` dengan:
  - `alpha = 0.01` → Learning rate kecil untuk pembelajaran yang halus.
  - `epoch = 50` → Maksimum 50 iterasi.
- `model.fit(X, t)` → Memulai proses pelatihan.

---

## 📁 3. `Backpropagration.py` — Kelas Backpropagation

File ini berisi definisi kelas `Backpropagation` yang mengimplementasikan **jaringan saraf tiruan (Neural Network)** 2-layer dengan algoritma backpropagation.

> **Arsitektur jaringan:** **2 neuron input → 2 neuron hidden → 1 neuron output**

---

### Blok 1: Import Library

```python
import numpy as np
import matplotlib.pyplot as plt
```

- `numpy` → Operasi matriks (dot product, random weight, dll).
- `matplotlib` → Visualisasi grafik error per epoch.

---

### Blok 2: Konstruktor & Inisialisasi Bobot

```python
class Backpropagation:
    def __init__(self, alpha, epoch, target_error):
        self.alpha = alpha
        self.epoch = epoch
        self.target_error = target_error
        self.n_input = 2
        self.n_hidden = 2
        self.n_output = 1
        self.w_hidden = np.random.rand(self.n_input, self.n_hidden)
        self.b_hidden = np.random.rand(1, self.n_hidden)
        self.w_output = np.random.rand(self.n_hidden, self.n_output)
        self.b_output = np.random.rand(1, self.n_output)
```

| Parameter | Penjelasan |
|-----------|-----------|
| `alpha` | Learning rate |
| `epoch` | Jumlah iterasi maksimum |
| `target_error` | Batas error untuk menghentikan pelatihan |
| `n_input = 2` | Jumlah neuron di lapisan input |
| `n_hidden = 2` | Jumlah neuron di lapisan hidden |
| `n_output = 1` | Jumlah neuron di lapisan output |
| `w_hidden` | Bobot dari input → hidden, ukuran **(2×2)**, inisialisasi **random** |
| `b_hidden` | Bias hidden layer, ukuran **(1×2)**, inisialisasi **random** |
| `w_output` | Bobot dari hidden → output, ukuran **(2×1)**, inisialisasi **random** |
| `b_output` | Bias output layer, ukuran **(1×1)**, inisialisasi **random** |

> **Tips:** Berbeda dengan Perceptron yang menggunakan bobot awal = 0, Backpropagation menggunakan **bobot awal random** untuk menghindari masalah simetri pada hidden layer.

---

### Blok 3: Fungsi Aktivasi Sigmoid Bipolar (tanh)

```python
def bi_sigmoid(self, x):
    return np.tanh(x)
```

- Menggunakan fungsi **tanh** (hyperbolic tangent) sebagai fungsi aktivasi.
- Output range: **[-1, 1]** → cocok untuk representasi bipolar.

---

### Blok 4: Turunan Fungsi Aktivasi

```python
def deriv_bi_sigmoid(self, x):
    return 1 - x**2
```

- Turunan dari `tanh(x)` adalah `1 - tanh²(x)`.
- Parameter `x` di sini adalah **output tanh** (bukan input), sehingga formula menjadi `1 - x²`.
- Digunakan saat **backward propagation** untuk menghitung gradien.

---

### Blok 5: Fungsi Plot Error

```python
def plot_error(self, x, epoch):
    plt.plot(range(1, epoch + 1), x, linestyle='-', color='b', label='Error')
    final_error = x[-1]
    plt.annotate(f'Epoch {epoch}, Error: {final_error:.4f}',
                 xy=(epoch, final_error),
                 xytext=(epoch - len(x) * 0.2, final_error + 0.05),
                 arrowprops=dict(facecolor='black', arrowstyle="->"),
                 fontsize=10, color='red')
    plt.title('Perbaikan Error Setiap Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Sum Square Error(SSE)')
    plt.grid(True)
    plt.legend()
    plt.show()
```

- Menampilkan **grafik penurunan error** selama pelatihan.
- `plt.annotate(...)` → Menambahkan label pada titik error terakhir dengan panah penunjuk.
- Sumbu X = Epoch, Sumbu Y = SSE.

---

### Blok 6: Fungsi Fit (Pelatihan Backpropagation)

#### 6a. Inisialisasi & File Output

```python
def fit(self, X, t):
    errors_per_epoch = []
    with open("hasilBackpropagation.txt", "w") as f:
        f.write("Masalah XOR dengan Backpropagation\n")
        # ... menulis info awal (input, target, bobot, bias, learning rate) ...
```

- `errors_per_epoch` → List untuk menyimpan SSE tiap epoch (untuk grafik).
- Menuliskan informasi awal ke file `hasilBackpropagation.txt`.

#### 6b. Forward Propagation

```python
        for xi, target in zip(X, t):
            # Input → Hidden Layer
            h_in = np.dot(xi, self.w_hidden) + self.b_hidden
            h = self.bi_sigmoid(h_in)
            # Hidden → Output Layer
            y_in = np.dot(h, self.w_output) + self.b_output
            y = self.bi_sigmoid(y_in)
```

Proses forward propagation terdiri dari 2 tahap:

1. **Input → Hidden Layer:**
   - `h_in = X · W_hidden + b_hidden` → Hitung net input hidden.
   - `h = tanh(h_in)` → Aktivasi hidden layer.

2. **Hidden → Output Layer:**
   - `y_in = h · W_output + b_output` → Hitung net input output.
   - `y = tanh(y_in)` → Aktivasi output layer (prediksi akhir).

#### 6c. Backward Propagation (Hitung Error & Delta)

```python
            # Error output
            error = target - y
            total_error += np.sum(error**2)
            # Delta output layer
            d_y = error * self.deriv_bi_sigmoid(y)
            # Error hidden layer
            error_h = np.dot(d_y, self.w_output.T)
            # Delta hidden layer
            d_h = error_h * self.deriv_bi_sigmoid(h)
```

| Variabel | Formula | Penjelasan |
|----------|---------|-----------|
| `error` | `t - y` | Selisih target dan output |
| `d_y` | `error × f'(y)` | **Delta output** = error × turunan aktivasi output |
| `error_h` | `d_y · W_output^T` | **Error hidden** = propagasi balik error dari output ke hidden |
| `d_h` | `error_h × f'(h)` | **Delta hidden** = error hidden × turunan aktivasi hidden |

> **Penting:** Ini adalah inti dari algoritma **backpropagation**: error dari output layer **dipropagasikan ke belakang** ke hidden layer menggunakan bobot yang ada.

#### 6d. Update Bobot & Bias

```python
            # Update bobot & bias output layer
            self.w_output += np.dot(h.T, d_y) * self.alpha
            self.b_output += np.sum(d_y, axis=0, keepdims=True) * self.alpha
            # Update bobot & bias hidden layer
            self.w_hidden += np.dot(xi.reshape(2,1), d_h) * self.alpha
            self.b_hidden += np.sum(d_h, axis=0, keepdims=True) * self.alpha
```

- **Rumus update bobot:** `W_baru = W_lama + α × (input^T · delta)`
- **Rumus update bias:** `b_baru = b_lama + α × delta`
- Update dilakukan untuk **kedua layer** (output dan hidden).

#### 6e. Evaluasi & Kondisi Berhenti

```python
            average_error = total_error / len(X)
            errors_per_epoch.append(average_error)
            if average_error < self.target_error or epoch + 1 == self.epoch:
                # ... menulis hasil akhir ...
                self.plot_error(errors_per_epoch, epoch + 1)
                break
```

- **SSE rata-rata** = total_error / jumlah data.
- **Kondisi berhenti:**
  1. SSE < `target_error` → Error sudah cukup kecil ✅
  2. Epoch mencapai maksimum → Dihentikan paksa ⏱️
- Memanggil `plot_error()` untuk menampilkan grafik penurunan error.

---

## 📁 4. `Backpropagration_xor.py` — Pemanggilan Backpropagation (Masalah XOR)

File ini adalah **script utama** yang memanggil kelas `Backpropagation` untuk menyelesaikan masalah gerbang logika **XOR** bipolar.

---

### Blok 1: Import Library

```python
import numpy as np
```

- Import `numpy` untuk membuat array input dan target.

---

### Blok 2: Inisialisasi Input dan Target

```python
X = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
t = np.array([[-1], [1], [1], [-1]])
```

- **Tabel kebenaran XOR bipolar:**

| x₁ | x₂ | Target (XOR) |
|----|-----|-------------|
| 1  | 1   | -1          |
| 1  | -1  | 1           |
| -1 | 1   | 1           |
| -1 | -1  | -1          |

> **Peringatan:** XOR adalah masalah **non-linearly separable** — artinya **tidak bisa diselesaikan** oleh Perceptron sederhana. Dibutuhkan minimal 1 hidden layer (Backpropagation) untuk menyelesaikannya.

---

### Blok 3: Pemanggilan Model

```python
model = Backpropagation(alpha=0.3, epoch=1000, target_error=0.001)
model.fit(X, t)
```

- Membuat objek `Backpropagation` dengan:
  - `alpha = 0.3` → Learning rate yang relatif besar untuk mempercepat konvergensi.
  - `epoch = 1000` → Maksimum 1000 iterasi (karena XOR lebih kompleks).
  - `target_error = 0.001` → Pelatihan berhenti jika SSE < 0.001.
- `model.fit(X, t)` → Memulai proses pelatihan.

---

## 🔑 Ringkasan Perbandingan

| Aspek | Perceptron | Backpropagation |
|-------|-----------|----------------|
| **Arsitektur** | Single layer (tanpa hidden layer) | Multi-layer (dengan hidden layer) |
| **Fungsi Aktivasi** | Step function (bipolar) | Sigmoid bipolar / tanh |
| **Update Bobot** | Delta Rule sederhana | Backpropagation (gradient descent) |
| **Inisialisasi Bobot** | Semua = 0 | Random |
| **Masalah yang Bisa Diselesaikan** | Linearly separable (AND, OR) | Non-linearly separable (XOR) |
| **Kondisi Berhenti** | SSE = 0 atau max epoch | SSE < target error atau max epoch |
| **Visualisasi** | Decision boundary per epoch | Grafik penurunan error |
