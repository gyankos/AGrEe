# AGrEe expressions → graph nodes (the contract of the lowering)

`name := expression` assigns; `=` compares; every sub-expression that is not the whole right-hand side becomes an implicit node `_n<k>` (numbered in evaluation order); a bare expression line is an implicit node too.
Expression notation is the preferred form and composes freely in a one-liner (`loss := Σ (y - t)² + λ Σ_i w[i]²`); the call form is for operators whose notation is the API. Both spellings of every symbol are accepted (`Σ`/`\sum`, `⊙`/`\odot`, …). Operators whose notation is "the API" are written `Name(T1,…,Tn; param=value, …)`; parameters follow the `;`.

| Written | Node | Parameters taken from the text |
|---|---|---|
| `Y[i,k] := Σ_j A[i,j] B[j,k]`, any product of ≥2 indexed tensors | EinsteinSum | equation from the labels: summed labels vanish, the others stay in the order of the left-hand side (else first appearance) |
| `A B` (plain 2-D tensors, juxtaposed) | EinsteinSum `ij,jk->ik`; `A B + C` with a bias `C` → Linear | – |
| `Σ T`, `Σ_j T[i,j]`, `Π`, `max _i`, `min _i` (a space: `max_i` is a name) (one tensor) | Aggregate SUM / PRODUCT / MAX / MIN | `retained_axes` = the axes whose label is not reduced; no label = all axes |
| `A + B + …` | CellWiseSum | – |
| `A ⊙ B ⊙ …`, `A · B` (tensors) | HadamardProduct | – |
| `A + s`, `A - s`, `s - A`, `A · s`, `A / s`, `-A` (s a number or an `int`/`float` constant) | ScalarAlgebra ADD / SUB / MUL | `scalar`, `lhs` (`A / s` is MUL by 1/s; `-A` is MUL by −1) |
| `\|A\|`, `A²` or `A^2`, `√A`, `e^A`, `2^A`, `ln A`, `log₂ A`, `log₁₀ A`, `tanh A`, `σ(A)` | Abs, Square, Sqrt, Exp, Exp2, Log, Log2, Log10, Tanh, Sigmoid | – |
| `[A]_{a}^{b}` | Clip | `min_val=a`, `max_val=b` |
| `A > c`, `>=`, `<`, `<=`, `=`, `!=`; `A >_{τ} c` | Filter | `mode`, `constant=c` (a number), `temperature=τ` |
| `a ∧_P b`, `∨_P`, `∧_G`, `∨_G` | ProductAnd, ProductOr, GoedelAnd, GoedelOr | – |
| `a ∧ b`, `a ∨ b`, `¬a` (no subscript) | Logical and / or / not | 0/1 masks |
| `a ∧̃_P b`, `∨̃_G` (`\tilde\wedge_P`) | AlternativeFuzzy | `t_norm` P/G, `op_type` AND/OR |
| `a ⊗ b`, `a ⊕_ε b` | LukasiewiczAnd, LukasiewiczOr (chain → n-ary) | `eps=ε` |
| `a ⇒_L b`, `a ⇒_G b` | FuzzyImplication | `mode` Lukasiewicz / Goedel |
| `if C then T else F` | Where | – |
| `∀_i T[i,j]`, `∃_i T[i,j]` | LogicalQuantifier AllCount / AllExist | `reduce_axes` from the labels |
| `Y[j,i] := X[i,j]` | Permute | `permutation` from the labels |
| `T[d; a:b]` | Slice | `dim=d`, `start=a`, `end=b` |
| `GatherNd(S, I)`, `OneHot(T; depth=k)`, `Reshape`, `Squeeze`, `Stack`, `Softmax`, `Conv1D`, `Linear`, `ReLU`, `LeakyReLU`, `GELU`, `SiLU`, `Logit`, `EinsteinSum(…; equation=…)`, … | by name | the `;` list; any catalogue operator can be called this way |

Axis labels come from the declared shapes (`in: static A [i,j]` names the axes `i`, `j`); an index list on a use may rename them positionally. A label that disagrees with the declared size is a compile error.

**Time.** In a loop, `h[t]` is the producer of the state `h` and `h[t-k]` its value k steps back (`h[t-1]` is the previous step; a state also needs a `states:` entry for its initial value); `x[t]` reads slice t of a `sequence` input.
`recurrent loop` = recurrence (BPTT), `fixpoint loop` = fixed point (implicit gradient); `tol`, `for steps N`, `warm-start`, `throw @not converged` map to the loop settings. `for steps N` sets the step count (default 1; N ≤ 0 means the length of the sequence inputs); `do steps` is `steps = 1`. A bare `sequence` input is accepted as well as `grad sequence`.

**Out / training.** `out: AdamW(loss){lr=0.01}` minimises the listed tensors and updates every tensor declared in `par:` (not `gradless`); `out: huber(y, target){delta=0.5}` registers a loss on `y` with target `target` (`dense` / `coo` / `stream` sets its input format); a bare name returns that tensor. `training with N steps`, `logging every N steps`, `max norm x`, `grad clip contribution v node v`, `track: a, b` map to the YAML `training`, `grad_clip` and `record`.

**Reserved words** (cannot be tensor names): program in par states out track static sequence grad zero rand fixpoint recurrent warm-start loop end training if then else dense coo stream int float true false max min ln log₂ log₁₀ tanh. Soft words usable as names: with seed scale gradless tol for steps do throw logging every norm clip contribution node off inf. `e` is the base of `e^x` unless a tensor `e` is declared.
