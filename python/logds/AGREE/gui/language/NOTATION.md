# AGrEe expressions → graph nodes (the contract of the lowering)

`name := expression` assigns; `=` compares (`==` too); a closing `;` is optional and also separates two statements on a line; every sub-expression that is not the whole right-hand side becomes an implicit node `_n<k>` (numbered in evaluation order); a bare expression line is an implicit node too.
Expression notation is the preferred form and composes freely in a one-liner (`loss := Σ (y - t)² + λ Σ_i w[i]²`); the call form is for operators whose notation is the API. Both spellings of every symbol are accepted (`Σ`/`\sum`, `⊙`/`\odot`, …). Operators whose notation is "the API" are written `Name(T1,…,Tn; param=value, …)`; parameters follow the `;`.

| Written | Node | Parameters taken from the text |
|---|---|---|
| `Y[i,k] := Σ_j A[i,j] B[j,k]`, any product of ≥2 indexed tensors | EinsteinSum | equation from the labels: summed labels vanish, the others stay in the order of the left-hand side (else first appearance) |
| `A B` (plain 2-D tensors, juxtaposed) | EinsteinSum `ij,jk->ik`; `X W + B` with a row bias `B [1,n]` → one Linear node (in any order, also inside a longer sum) | – |
| `Σ_{k,l} A[i,k] B[k,l] C[l,j]`, `Σ_k A[i,k] Σ_l B[k,l] C[l,j]`, `Σ_l (Σ_k A[i,k] B[k,l]) C[l,j]` | ONE EinsteinSum `ik,kl,lj->ij`: any number of factors and indices, however the sum is bracketed (an inner index that also appears outside is its own index) | equation from the labels |
| `Σ_k S[k,k]` (an index repeated in one tensor) | EinsteinSum `kk->` (the trace) | – |
| `[h, 0]`, `[1,2,3; 4,5,6]`, `\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}` (numbers, sizes of axes, constants) | a constant tensor: a `gradless` parameter with its cells | `;` separates the rows |
| `[A[v], A[v+1]]`, `[h, 0]` with `h` an input (tensors) | Stack (rows of rows: Stack of Stacks) | one more leading axis |
| `A[1,0]`, `A[1]`, `A[h,0]`, `A[v]`, `A[v+1]`, `A[I]` | GatherNd: the values address the leading axes (all of them: one cell; fewer: a sub-tensor; `I [n,k]`: n of them). A sparse `A` is not expanded | indices start at 0 |
| `A[i,0]`, `C[q,5]`, `A[i,h,k]`, `A[v,j]` (axis names and values in one index, any rank) | the value positions are read out, the named axes stay: Slice + Squeeze for positions known when compiled (a sparse `A` stays sparse when run without the JIT), GatherNd for run-time values | a vector covers one axis per element; the items cover exactly the rank of `A` |
| `Σ T`, `Σ_j T[i,j]`, `Π`, `max_i`, `min_i` (one tensor) | Aggregate SUM / PRODUCT / MAX / MIN | `retained_axes` = the axes whose label is not reduced; no label = all axes |
| `A + B + …` | CellWiseSum | – |
| `A ⊙ B ⊙ …`, `A · B` (tensors) | HadamardProduct | – |
| `A + s`, `A - s`, `s - A`, `A · s`, `A / s`, `-A` (s a number or an `int`/`float` constant) | ScalarAlgebra ADD / SUB / MUL | `scalar`, `lhs` (`A / s` is MUL by 1/s; `-A` is MUL by −1). `A / B` and `s / A` are compile errors: division by a tensor is not defined |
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

**Axis names or values** in `T[…]`: a bare name is an axis label (`W[h,m]`), also when a tensor has the same name (`h`). An item is a value when it is not a bare name (`1`, `v+1`), or when it names a declared tensor or constant that is no axis name, no index of an enclosing Σ and no index of the left-hand side. A list of values only selects cells; a list with both keeps the named axes and can be a factor of a sum (`Z := Σ_j A[i,j,k] B[j,k,t,q] C[q,5]` sums `j`; write `Σ_{j,k,q}` to sum more). A numeric input (`in: static h int`) is a value that is given at run time; the size of a named axis is a value when it is known where the program is compiled (`dims`, `sizes=`).

**Lists as operator parameters** take names: `Reshape(A; new_shape=s)` with `s := [3,2]`, `new_shape=[n, 2]`, `OneHot(x; depth=k)`. They must be known at compile time (they decide shapes).

The engine of an EinsteinSum written this way is the model's (`auto`, the learned route decision, unless `load(..., engine="legacy")`); the call form `EinsteinSum(A, B; equation="ij,jk->ik", engine="legacy")` is only needed to pin one node.

Axis labels come from the declared shapes (`in: static A [i,j]` names the axes `i`, `j`); an index list on a use may rename them positionally. A label that disagrees with the declared size is a compile error.

**Axis sizes** live in the model (`axes: {h: 4, m: 3}` in the YAML, `--dim h=4` on the command line, the palette of the editor): `par: rand W [m,h]` keeps its names in both forms. A size that is not given is not an error: the program compiles with the name, and the size is read from the tensors when they are loaded (`load`, `fit`, a tensor file); only running or drawing the compiled graph before any tensor has it reports it. A size the program uses as a number (`/ h`) has to be given. An axis of an input may stay without a size (a batch). **Constants**: a `static` input, or a `gradless` parameter; the cells of either come from the `data` section under its name. The cells of a parameter or a state can be written in the program: `gradless C [1,h] := [0, 2.5, 0]`, rows separated by `;`: `par: M := [1, 2; 3, 4]` (the shape may then be left out). The editor draws them as a matrix, and `a / b` as a fraction; the text appears when the cursor is on them. `\frac{a}{b}` and `\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}` are turned into the two notations as they are typed or pasted.

**Time.** In a loop, `h[t]` is the producer of the state `h` and `h[t-k]` its value k steps back (`h[t-1]` is the previous step, any k ≥ 1 in a recurrence; a state also needs a `states:` entry for its initial value); `x[t]` reads slice t of a `sequence` input.
`recurrent loop` = recurrence (BPTT), `fixpoint loop` = fixed point (implicit gradient); `tol`, `for steps N`, `warm-start`, `throw @not converged` map to the loop settings. `for steps N` sets the step count (default 1; N ≤ 0 means the length of the sequence inputs); `do steps` is `steps = 1`. A bare `sequence` input is accepted as well as `grad sequence`.

**Out / training.** `out: AdamW(loss){lr=0.01}` minimises the listed tensors and updates every tensor declared in `par:` (not `gradless`). Several optimizers may be listed, each identified by its name, not by its type: `fast := AdamW(lossA){lr=0.05}`, `slow := AdamW(lossB){lr=0.001}` (without a name it is called by its type; names are distinct). Each minimises its own tensors and updates the parameters these depend on, with gradients taken at the same point, before any update; a listed tensor that has a declared loss is minimised through that loss, and every declared loss must then be named by an optimizer; `out: huber(y, target){delta=0.5}` registers a loss on `y` with target `target` (`dense` / `coo` / `stream` sets its input format); a bare name returns that tensor: any tensor of the graph, also one that other nodes read (a run returns its value with the final parameters). `training with N steps`, `logging every N steps`, `max norm x`, `grad clip contribution v node v`, `track: a, b` map to the YAML `training`, `grad_clip` and `record`.

**Names** are variablesWrittenLikeThis: letters (Greek ones too, except Σ and Π) and digits, no `_`, which only starts a subscript (`Σ_j`, `max_i`, `∧_P`). The engine's own names keep theirs where they are expected (`weight_decay=`, `cross_entropy(…)`). A YAML file whose names have underscores is renamed on opening (`X_Input` → `XInput`).

**A minus** between two terms is a subtraction; it negates only at the start of a product (`-A B`).

**Both ways.** The YAML is the serialised graph; a program compiles to it and `to_program` writes a program back from it, with implicit nodes folded into their expression. `backend`, `checkpoint`, `dot` and the `data` of inputs, or of tensors larger than 8 × 8, exist in the YAML only.

**Reserved words** (cannot be tensor names): program in par states out track static sequence grad zero rand fixpoint recurrent warm-start loop end training if then else dense coo stream int float true false max min ln log₂ log₁₀ tanh. Soft words usable as names: with seed scale gradless tol for steps do throw logging every norm clip contribution node off inf. `e` is the base of `e^x` unless a tensor `e` is declared.
