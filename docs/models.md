# Built-in Scientific Models Reference

Every built-in model in `batchfit` provides:
1. **Vectorized evaluation** `eval(x, params)` over `(B, N)`.
2. **Exact analytical Jacobian** `jacobian(x, params)` over `(B, N, P)` (verified against central finite differences in CI).
3. **Vectorized automatic initial guess** `guess(x, y)` over `(B, P)`.

## 1D Models (`batchfit.fit`)

| Key | Class | Formula | Parameters |
|---|---|---|---|
| `linear` | `Linear` | $a x + b$ | `a, b` |
| `poly2`..`poly12` | `Polynomial(d)` | $\sum_{k=0}^d c_k x^k$ | `c0 .. cd` |
| `exponential` (`exp`) | `Exponential` | $a e^{b x} + c$ | `a, b, c` |
| `double_exponential` (`exp2`) | `DoubleExponential` | $a_1 e^{b_1 x} + a_2 e^{b_2 x} + c$ | `a1, b1, a2, b2, c` |
| `power` | `Power` | $a x^b + c$ | `a, b, c` |
| `gaussian` (`gauss`) | `Gaussian` | $A \exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right) + c$ | `A, mu, sigma, c` |
| `lorentzian` (`lorentz`) | `Lorentzian` | $A \frac{\gamma^2}{(x-x_0)^2 + \gamma^2} + c$ | `A, x0, gamma, c` |
| `voigt` (`pseudo_voigt`) | `PseudoVoigt` | $A[\eta L(x) + (1-\eta) G(x)] + c$ | `A, x0, gamma, eta, c` |
| `gaussian2`..`12`, `lorentzian<K>`, `voigt<K>` | `MultiPeak(K, type)` | $\sum_{k=1}^K \text{Peak}_k(x) + c$ | `A1, ..., c` |
| `logistic` (`sigmoid`) | `Logistic` | $\frac{L}{1 + e^{-k(x-x_0)}} + c$ | `L, k, x0, c` |
| `sine` (`sin`) | `Sine` | $A \sin(\omega x + \phi) + c$ | `A, omega, phi, c` |
| `damped_sine` | `DampedSine` | $A e^{-\gamma x} \sin(\omega x + \phi) + c$ | `A, gamma, omega, phi, c` |
| `michaelis_menten` (`mm`) | `MichaelisMenten` | $\frac{V_{\max} x}{K_m + x}$ | `Vmax, Km` |

## 2D Surface Models (`batchfit.fit_surface`)

| Key | Class | Formula | Parameters |
|---|---|---|---|
| `plane2d` (`plane`) | `Plane2D` | $a x + b y + c$ | `a, b, c` |
| `poly2d` | `Poly2D` | $c_{00} + c_{10}x + c_{01}y + c_{20}x^2 + c_{11}xy + c_{02}y^2$ | `c00..c02` |
| `gaussian2d` (`gauss2d`) | `Gaussian2D` | $A \exp\left(-\frac{(x-x_0)^2}{2\sigma_x^2} - \frac{(y-y_0)^2}{2\sigma_y^2}\right) + c$ | `A, x0, y0, sx, sy, c` |
| Custom string | `CustomSurfaceModel` | Any safe AST expression in `x, y` | Auto-detected |
