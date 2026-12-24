# Math Foundation for ML — Revision Notes

---

## Lec 02: Fields and Their Properties – Algebraic Tools for ML
### Key ideas
- Vector = **ordered n-tuple** of numbers (real here): u = (u₁,…,uₙ), uᵢ ∈ ℝ. Meaning depends on context (e.g. patient record: BP, glucose, pulse, heart rate, SpO₂).
- Data matrix: N samples × d features → **rows = samples, columns = features** (e.g. 100 patients × 5 parameters).
- Vector components come from a **field F** (a non-empty set with + and ·) satisfying:
  1. ∃ 0: a + 0 = a (additive identity)
  2. a, b ∈ F ⇒ a + b ∈ F (closure under +)
  3. ∀a ∃ −a: a + (−a) = 0 (additive inverse)
  4. ∃ 1: a·1 = a (multiplicative identity)
  5. a, b ∈ F ⇒ a·b ∈ F (closure under ·)
  6. ∀ a ≠ 0 ∃ unique a⁻¹: a·a⁻¹ = 1 (multiplicative inverse) — the key restrictive one
  (commutativity, associativity, distributivity assumed)
- Examples: ℝ, ℂ are fields. **ℤ is not** (2⁻¹ = ½ ∉ ℤ). **ℤ mod 5 = {0,1,2,3,4} is a field** (+ and × mod 5).
- ℤ₅ inverses: additive 1↔4, 2↔3, 0↔0; multiplicative 1⁻¹=1, 2⁻¹=3, 3⁻¹=2, 4⁻¹=4 (a·a⁻¹ ≡ 1 mod 5).
- Open question for next lecture: is ℤₙ a field for every n?
### ML connection
- Feature vectors live in ℝᵈ — ℝ being a field is what makes scaling, adding and "dividing" in ML algorithms valid.
- Data matrix convention (rows = samples, columns = features) is used throughout ML (X ∈ ℝ^{N×d}).
- Finite fields like ℤₚ appear in cryptography and coding theory; ML itself uses ℝ.
### Quick recall
- Q: Which field property does ℤ fail? → Multiplicative inverse (only ±1 have integer inverses).
- Q: Is ℤ mod 5 a field? → Yes; every non-zero element has a multiplicative inverse mod 5.
- Q: Rows vs columns of a data matrix? → Rows = samples, columns = features.

---

## Lec 03: Fields, Vector Spaces
### Key ideas
- **Field** F: non-empty set closed under + and ×, with additive identity 0, additive inverses, and a multiplicative inverse for every nonzero element. ℝ is a field; ℤ is not (inverses are fractions).
- **ℤₙ** = remainders mod n with + and × mod n. ℤ₅ is a field; ℤ₆ is not: 2, 3, 4 have no inverse (gcd(k, 6) ≠ 1, products give 0 or never 1).
- Rule: **ℤₙ is a field ⇔ n is prime** (every nonzero k is coprime to n, so k⁻¹ exists). ℤ₂ = {0,1}: addition = XOR, multiplication = AND (why binary uses only 0/1: remainders mod 2).
- **Vector space V over field F**: non-empty set of "vectors" with vector addition and scalar multiplication (scalars from F) such that:
  - Closure: u+v ∈ V, αu ∈ V
  - Commutativity: u+v = v+u; Associativity: (u+v)+w = u+(v+w), (αβ)u = α(βu)
  - Distributivity: α(u+v) = αu+αv, (α+β)u = αu+βu
  - Zero vector 0: 0+u = u; additive inverse −u: u+(−u) = 0; scalar identity 1·u = u
- **Building vectors**: take n copies of ℝ → ℝⁿ = ℝ×…×ℝ; u = (u₁,…,uₙ), each component a field element.
- Operations are component-wise: u+v = (u₁+v₁, …, uₙ+vₙ); αu = (αu₁, …, αuₙ). The + and × on components are field operations; the vector + and scalar × are different (overloaded) operations.
### Worked example
ℤ₆ multiplication gives 0 for 2·3 and 3·4 (zero divisors) and no 1 appears in rows 2, 3, 4 → no inverses → not a field. ℤ₅ rows each contain a 1 → field.
### ML connection
- Data points (feature vectors) live in ℝⁿ: n features = n components; ML almost always works over the real field.
- Vector addition and scaling (averaging, gradient steps w ← w − η∇L) rely on the vector-space closure axioms.
- Finite fields (ℤ₂) underlie binary representations, hashing, and coding/cryptography used in ML systems.
### Quick recall
- When is ℤₙ a field? → Exactly when n is prime.
- What extra structure does a field give beyond a ring like ℤ? → Multiplicative inverses for all nonzero elements.
- How is a vector in ℝⁿ built? → Cartesian product of n copies of the field; ops are component-wise.
---

## Lec 04: Vector Spaces and Subspaces
### Key ideas
- Quick test for a vector space (over ℝ): non-empty, closed under addition, closed under scalar multiplication, contains the zero vector.
- Examples of vector spaces over ℝ:
  - the field itself (ℝ over ℝ); ℝⁿ (ℝ², ℝ³, …)
  - polynomials of degree ≤ n with real coefficients
  - n×n real matrices; real symmetric matrices
  - continuous functions of t on (−∞, ∞)
- **Subspace**: a subset of a vector space V that is itself a vector space under V's operations. Check: contains 0, closed under +, closed under scalar ×.
- Sₖ = {(x₁, kx₁) : x₁ ∈ ℝ} is a line through the origin in ℝ² → a subspace. Any line through the origin is a subspace of ℝ²; a plane through the origin is a subspace of ℝⁿ; any linear geometry through the origin is.
- Trivial subspaces: V itself and {0}.
- A line not through the origin is NOT a subspace (no zero vector, not closed).
- Subspaces partition/structure the space; the subspaces tied to a linear transformation matter later.
- Open questions that motivate next lectures: (1) how to combine vectors → linear combinations; (2) how to study a transformation on infinitely many vectors → use a basis.
### Worked example
S₀ = {(x₁, 0)} (x-axis): (u₁,0)+(v₁,0) = (u₁+v₁, 0) ∈ S₀; α(u₁,0) ∈ S₀; (0,0) ∈ S₀ → subspace.
### ML connection
- Feature spaces are ℝⁿ; function spaces (continuous functions) are the setting for kernel methods and neural-network function classes.
- Data often lies near a low-dimensional subspace of ℝⁿ (PCA finds it).
- Subspaces associated with a matrix (column space, null space) govern solvability of Ax = b in regression.
### Quick recall
- Three checks for a subspace? → Contains 0, closed under +, closed under scalar ×.
- Is the line y = x + 1 a subspace of ℝ²? → No; it misses the origin.
- Smallest subspace of any V? → {0}.
---

## Lec 05: Combining Vectors and Linear Independence
### Key ideas
- **Linear combination** of u₁,…,u_k (n-component): v = α₁u₁ + α₂u₂ + … + α_k u_k, scalars αᵢ ∈ F.
- Special cases:
  - Standard unit vectors: (v₁,v₂) = v₁(1,0) + v₂(0,1), e.g. (3,4) = 3e₁ + 4e₂.
  - All αᵢ = 1 → plain sum (parallelogram rule geometrically).
  - All αᵢ = 1/n → **average vector** (1/n)Σuᵢ.
  - **Affine combination**: coefficients sum to 1 (Σαᵢ = 1).
  - **Convex combination**: affine with all αᵢ ≥ 0 (weighted average).
  - Picking αᵢ = 1, others 0 returns uᵢ itself.
- **Linear dependence**: u₁,…,uₙ are dependent if ∃ scalars not all zero with α₁u₁ + … + αₙuₙ = 0.
- Equivalent: some vector is a linear combination of the others → **redundancy**.
- The trivial combination (all αᵢ = 0) always gives 0; dependence means a nontrivial one also exists.
- Any set containing the zero vector is dependent (put nonzero weight on 0).
### Worked example
u₁ = (2,1), u₂ = (1,2), u₃ = (3,3): u₁ + u₂ − u₃ = 0 (also 2u₁+2u₂−2u₃ = 0) → dependent.
### ML connection
- Model outputs are linear combinations: ŷ = Σ wᵢxᵢ (linear regression), neuron pre-activation w·x + b.
- Averages (centroids in k-means, mean of embeddings, ensemble averaging) are convex combinations.
- Linearly dependent (collinear) features give redundancy and non-unique weights, e.g. multicollinearity.
- Softmax attention outputs are convex combinations of value vectors.
### Quick recall
- Affine vs convex combination? → Affine: Σα = 1; convex: Σα = 1 and all α ≥ 0.
- Definition of linear dependence? → A nontrivial combination (not all α zero) equals 0.
- Does a set with 0 vector count as independent? → No, always dependent.
---

## Lec 06: Basis and Dimension
### Key ideas
- **Linearly independent**: α₁u₁ + … + α_k u_k = 0 ⇒ all αᵢ = 0 (only the trivial combination gives 0).
- Facts:
  - Independent set never contains 0; a single vector is independent iff it is nonzero.
  - Any subset of an independent set is independent; any superset of a dependent set is dependent.
  - Two vectors are independent iff neither is a multiple of the other (different directions). For >2 vectors, also check no vector is a combination of the others (e.g. u, v, u+v are dependent).
  - n vectors in ℝⁿ: put as columns of a matrix; det ≠ 0 ⇔ independent.
- **Span**(u₁,…,u_k) = set of all linear combinations; it is always a subspace (smallest subspace containing the vectors).
- **Basis** of a space/subspace: linearly independent set whose span is the whole space. Example: (2,1),(1,2) span all ℝ².
- **Unique representation**: if u₁…u_k independent and x = Σαᵢuᵢ = Σβᵢuᵢ, then Σ(αᵢ−βᵢ)uᵢ = 0 ⇒ αᵢ = βᵢ. Coordinates w.r.t. a basis are unique.
- Many bases exist (ℝ²: {e₁,e₂}, {(2,1),(1,2)}, …) but all have the same number of vectors = **dimension**; dim ℝⁿ = n.
- Strategy for transformations: know what a map does to the basis vectors ⇒ know it everywhere (basis = "sampling set").
### Worked example
v = (3,3) in basis {(2,1),(1,2)}: v = 1·(2,1) + 1·(1,2), coefficients (1,1) unique.
### ML connection
- Feature vectors in ℝⁿ are coordinates w.r.t. a basis; changing basis (PCA, Fourier, wavelets) re-expresses data.
- Dimension = degrees of freedom/number of independent features; independent features avoid redundancy and multicollinearity.
- Linear layers are fully determined by their action on basis vectors (columns of the weight matrix).
- Span of the data's feature columns is the set of outputs a linear model can produce.
### Quick recall
- Test for independence of n vectors in ℝⁿ? → det of the matrix of the vectors ≠ 0.
- What is dimension? → Number of vectors in any basis.
- Why are basis coordinates unique? → Difference of two representations is a combination equal to 0, forcing all coefficients equal.
---

## Lec 07: Linear Transformation - Intuition
### Key ideas
- A linear transformation maps vectors of one space to another, respecting vector addition and scalar multiplication; it is represented by a matrix: b = Ax.
- 2×2 case: A = [[a₁₁,a₁₂],[a₂₁,a₂₂]], x = (x₁,x₂) → b = (a₁₁x₁ + a₁₂x₂, a₂₁x₁ + a₂₂x₂).
- Geometric examples (columns of A = where e₁, e₂ land):
| A | Effect |
|---|---|
| [[1,0],[0,1]] | Identity: x ↦ x |
| [[0,1],[1,0]] | Reflection about y = x (swaps components): (3,1) ↦ (1,3) |
| [[0,−1],[1,0]] | Rotation by 90° counter-clockwise: e₁ ↦ e₂, e₂ ↦ −e₁ |
| [[1,1],[0,1]] | Shear along x₁: (x₁,x₂) ↦ (x₁+x₂, x₂) (regular → italic font) |
- Shear along x₂: [[1,0],[1,1]]. Reflection can use any mirror line through the origin.
- Transform a whole shape by applying A to the matrix whose columns are its vertices (AX).
- Invertible transformations (e.g. shear) can be undone via A⁻¹.
- Analogy with functions: domain vs range; not every output vector need be reached (range of a matrix), leading to range and kernel next.
### Worked example
Shear [[1,1],[0,1]] sends (2,2) → (4,2), (3,2) → (5,2), (4,3) → (7,3); x₂ unchanged, shape tilts.
### ML connection
- A dense layer (before activation) is a linear transformation x ↦ Wx; neural nets are stacks of these plus nonlinearities.
- Data preprocessing (whitening, scaling, rotation in PCA) are matrix transformations of the data matrix.
- Image augmentation (rotation, reflection, shear) is applying matrices to pixel coordinates.
- Embedding projections and attention projections (W_Q, W_K, W_V) are linear maps.
### Quick recall
- Where do e₁, e₂ go under a matrix A? → To its first and second columns.
- Matrix for 90° rotation? → [[0,−1],[1,0]].
- What does [[1,1],[0,1]] do? → Shear: x₁ ↦ x₁ + x₂, x₂ fixed.
---

## Lec 08: Subspaces associated with Linear Transformations
### Key ideas
- T: ℝⁿ → ℝᵐ, x ↦ T(x) = Ax with A an m×n matrix. Domain ℝⁿ, codomain ℝᵐ, T(x) = image of x.
- **Range of T** = {T(x) : x ∈ ℝⁿ} = {b : b = Ax}.
- Ax = x₁a₁ + x₂a₂ + … + xₙaₙ (aⱼ = columns of A) → Ax is a linear combination of the columns of A.
- So range(T) = span of columns = **column space of A**, a subspace of ℝᵐ (may not fill ℝᵐ).
- **Kernel of T** = {x ∈ ℝⁿ : T(x) = 0} = solutions of the homogeneous system Ax = 0 = **null space of A**, a subspace of ℝⁿ.
- **Linearity** (W₁ → W₂): (i) T(u₁+u₂) = T(u₁)+T(u₂), (ii) T(αu) = αT(u).
- Consequence: for x = Σαᵢvᵢ in a basis, T(x) = Σαᵢ T(vᵢ). So T is determined by its action on a basis, and basis coordinates are unique.
### Worked example
A = [[2,1],[4,2]]: Ax = (2x₁+x₂, 4x₁+2x₂). x = (1,−2) ↦ (0,0). Kernel = line x₂ = −2x₁ through the origin; column space = multiples of (2,4) (second row is twice the first).
### ML connection
- Linear regression: Xw = y solvable only if y ∈ column space of X; least squares projects y onto it.
- Kernel directions are inputs a linear layer ignores (information lost); non-trivial null space means non-unique weights/ill-posed problems.
- Understanding a model = understanding its action on a basis (e.g. columns of the weight matrix).
- Dimension of column space (rank) measures how many independent feature directions a layer preserves.
### Quick recall
- Range of A in words? → Column space: all linear combinations of columns of A.
- Kernel of A? → All x with Ax = 0 (null space), subspace of ℝⁿ.
- Two linearity conditions? → T(u+v) = T(u)+T(v) and T(αu) = αT(u).
---

## Lec 09: Matrix representation of Linear Transformation
### Key ideas
- Linear map T: V→W satisfies T(0)=0, T(u+v)=T(u)+T(v), T(αu)=αT(u). Equivalent: T(αu+βv)=αT(u)+βT(v).
- T sends a line through the origin to a line through the origin, **or collapses it to the origin** (same for planes → plane/line/point).
- **Kernel** (null space) of T = {x ∈ V : T(x)=0}; for matrix A it is the null space {x : Ax=0}.
- **T is completely determined by its action on a basis**: if v₁..v_k is a basis of V and w₁..w_k are any vectors in W, there is a unique linear T with T(vᵢ)=wᵢ.
  - Proof idea: v=Σαᵢvᵢ ⇒ T(v)=Σαᵢwᵢ; this definition is additive and homogeneous; uniqueness follows from basis expansion being unique.
- **Getting the matrix**: write x=x₁e₁+…+x_ne_n, so T(x)=x₁T(e₁)+…+x_nT(e_n). The matrix has columns T(e₁),…,T(e_n): M = [T(e₁) … T(e_n)], T(x)=Mx.
- Domain/codomain need not be equal size (Rⁿ→Rᵐ gives an m×n matrix) – next lecture.
### Worked example
T(x,y)=(x+y, x−y). T(e₁)=(1,1), T(e₂)=(1,−1) ⇒ M = [[1,1],[1,−1]].
A=[[2,1],[2,1]] sends every (k,−2k) to 0: a whole line is in the kernel.
### ML connection
- A weight matrix W in a layer is the matrix of a linear map; its columns are the images of the input basis (feature) directions.
- Linearity means a model's behaviour on all inputs is fixed by its behaviour on a basis — why linear models need only n parameters per output.
- Non-trivial kernel = information lost: inputs differing by a kernel vector give identical outputs (rank-deficient features, collinearity).
### Quick recall
- Where does a linear map send 0? → To 0.
- How to build the matrix of T? → Columns are T(e₁),…,T(e_n).
- What is the kernel? → All x with T(x)=0 (null space of the matrix).
---

## Lec 10: Examples of Linear Transformation
### Key ideas
- Standard matrix of T: Rⁿ→Rᵐ is M=[T(e₁)…T(e_n)], size m×n.
- Common R² maps (columns = images of e₁,e₂):

| Map | Rule | Matrix |
|---|---|---|
| Zero map | (x,y)→(0,0) | [[0,0],[0,0]] |
| Swap / reflect about y=x | (x,y)→(y,x) | [[0,1],[1,0]] |
| Reflect about y-axis | (x,y)→(−x,y) | [[−1,0],[0,1]] |
| Reflect about x-axis | (x,y)→(x,−y) | [[1,0],[0,−1]] |

- Row swap in elimination is multiplication by a matrix like [[0,1],[1,0]].
- R²→R³ example: (x,y)→(x, x+y, y) has matrix [[1,0],[1,1],[0,1]]. R³→R²: (x₁,x₂,x₃)→(x₁+x₂, x₃) has matrix [[1,1,0],[0,0,1]].
- Image of Rⁿ under T is spanned by the columns of M, so R²→R³ can reach at most a 2-D subspace of R³ (never onto); R³→R² can be onto (projection-like).
- **Range(T)** = column space of M; **Kernel(T)** = null space of M (solutions of Mx=0, x∈Rⁿ).
- dim(range)=rank, dim(kernel)=nullity; rank + nullity = n (number of columns).
- **Composition**: T=T₂∘T₁ is linear; if T₁↔A and T₂↔B then T↔BA (matrix product).
- Teaser: for T(x,y)=(2x+y, x+2y), M=[[2,1],[1,2]]; are there vectors only scaled (like e^{ax} under d/dx)? → eigenvectors.
### Worked example
R²→R³, T(x,y)=(x,x+y,y): T(e₁)=(1,1,0), T(e₂)=(0,1,1) ⇒ M=[[1,0],[1,1],[0,1]]; range is a plane in R³.
### ML connection
- Layers mapping d_in→d_out features are m×n matrices; dimension reduction (R³→R²) is a projection-type map.
- Range = what outputs a model can possibly produce; kernel = input directions the model ignores.
- Stacked linear layers compose to a single matrix product BA; nonlinearities are needed to avoid collapse to one linear map.
- Reflections/rotations/scalings are data augmentations and preprocessing transforms.
### Quick recall
- Matrix of composition T₂∘T₁? → BA (B for T₂, A for T₁).
- Range of T in matrix terms? → Column space of M.
- Rank–nullity? → rank + nullity = number of columns.
---

## Lec 11: Eigenvalues and Eigenvectors
### Key ideas
- Question: for a linear map T: V→V, are there nonzero u whose direction is unchanged, T(u)=λu?
- **Eigenvector**: nonzero u with Au=λu; **eigenvalue** λ is the scaling factor (λ>1 stretch, 0<λ<1 compress, λ<0 flips). Zero vector is excluded (no direction).
- Only square (n×n) matrices (maps Rⁿ→Rⁿ) have eigenvalues.
- Derivation: Au=λu ⇒ (A−λI)u=0 with u≠0 ⇒ A−λI singular ⇒ **det(A−λI)=0** (characteristic equation). Its roots are the eigenvalues; for each λ solve (A−λI)u=0 for eigenvectors.
- Any scalar multiple of an eigenvector is again an eigenvector; the eigenvectors for a λ (plus 0) form a line/subspace through the origin = **invariant subspace** (eigenspace).
- Analogy: d/dx e^{ax}=a e^{ax} — the function is only scaled.
### Worked example
A=[[2,1],[1,2]]: det(A−λI)=(2−λ)²−1=λ²−4λ+3=(λ−3)(λ−1) ⇒ λ=3, 1.
λ=3: (A−3I)u=0 ⇒ u₁=u₂ ⇒ u=t(1,1). λ=1: u₁=−u₂ ⇒ v=s(1,−1). Check A(1,1)=3(1,1), A(1,−1)=1(1,−1).
### ML connection
- Eigenvectors of the covariance matrix are principal components (PCA); eigenvalues are the variance along them.
- Eigenvalues of the Hessian describe curvature and condition number in optimization.
- Eigenvectors/values underlie PageRank, spectral clustering and stability of recurrent networks.
### Quick recall
- Equation for eigenvalues? → det(A−λI)=0.
- Why must the eigenvector be nonzero? → The zero vector has no direction and always satisfies A0=λ0.
- Eigenpairs of [[2,1],[1,2]]? → (3,(1,1)) and (1,(1,−1)).
---

## Lec 12: Multiplicity of Eigen Values
### Key ideas
- det(A−λI) is a degree-n polynomial ⇒ n roots (counted with multiplicity, possibly complex). Three cases: distinct, repeated, complex.
- **Eigenvectors for distinct eigenvalues are linearly independent.**
  - Proof (2×2): α₁u+α₂v=0. Apply A: α₁λ₁u+α₂λ₂v=0. Multiply original by λ₁ and subtract: α₂(λ₁−λ₂)v=0 ⇒ α₂=0 (λ₁≠λ₂, v≠0) ⇒ α₁=0. Extends to n by induction.
- **Algebraic multiplicity (AM)** of λ = number of times it is a root of the characteristic polynomial.
- **Geometric multiplicity (GM)** of λ = number of linearly independent eigenvectors = dim of null space of (A−λI).
- Always 1 ≤ GM ≤ AM. If GM<AM, λ is **deficient** (defective).
- Repeated roots: A=[[1,1],[0,1]] (shear): λ=1 twice, only eigenvector (1,0) ⇒ AM=2, GM=1, deficient. Identity I is an exception (every vector is an eigenvector, GM=AM).
- Complex roots: rotation by 90°, A=[[0,−1],[1,0]]: λ²+1=0 ⇒ λ=±i. A rotation reorients every vector, so no real invariant direction (except 0°, 180°, 360°).
### Worked example
A=[[2,1],[1,2]]: λ=3 (AM=1, GM=1, v=(1,1)); λ=1 (AM=1, GM=1, v=(1,−1)); distinct ⇒ independent eigenvectors.
### ML connection
- Real data matrices/covariances (symmetric) have real eigenvalues, but general weight matrices (e.g., RNN recurrences) can have complex eigenvalues signalling rotation/oscillation.
- Defective matrices cannot be diagonalized, which affects stability analysis and matrix-power computations.
- Independent eigenvectors give a usable basis (feature directions), which fails when eigenvalues are deficient.
### Quick recall
- Eigenvectors of distinct eigenvalues are...? → Linearly independent.
- Relation between GM and AM? → GM ≤ AM; GM<AM means deficient.
- Why does a 2D rotation have complex eigenvalues? → It changes every direction, so no real eigenvector exists.
---

## Lec 13: Diagonalization of Matrix
### Key ideas
- Take n×n A with n linearly independent eigenvectors (e.g., distinct eigenvalues). Let P=[u₁ … u_n] (eigenvectors as columns) and D=diag(λ₁,…,λ_n).
- AP=[Au₁…Au_n]=[λ₁u₁…λ_nu_n]=PD. Independent columns ⇒ P invertible ⇒
  - **A = PDP⁻¹** (eigendecomposition), equivalently **P⁻¹AP = D** (diagonalization).
- **Matrix powers**: Aᵏ = PDᵏP⁻¹, with Dᵏ=diag(λ₁ᵏ,…,λ_nᵏ) — only n scalar powers instead of repeated n×n multiplications.
- Also: det A = ∏λᵢ, trace A = Σλᵢ; for triangular matrices the eigenvalues are the diagonal entries.
- **Not diagonalizable** if some eigenvalue is deficient (GM<AM): then Σ GM(λᵢ) < n, so there are fewer than n independent eigenvectors, P is singular, and PDP⁻¹ fails. Example: [[1,1],[0,1]].
- Condition: A is diagonalizable ⇔ it has n linearly independent eigenvectors ⇔ GM=AM for every eigenvalue.
### Worked example
A=[[1,1],[0,1]]: λ=1 (AM 2), only eigenvector (1,0) ⇒ P=[[1,1],[0,0]] singular ⇒ not diagonalizable.
For A=PDP⁻¹: A²=PDP⁻¹PDP⁻¹=PD²P⁻¹.
### ML connection
- Computing Aᵏ quickly matters for Markov chains / PageRank (steady state) and analysing RNN dynamics (Wᵏ explodes if |λ|>1, vanishes if |λ|<1).
- Diagonalization changes basis to eigen-coordinates where the map is just independent scalings (PCA, whitening, decoupling in linear dynamical systems).
- Closed-form functions of matrices (e.g., exp(A)) in continuous-time models use PDᵏP⁻¹-type formulas.
### Quick recall
- Eigendecomposition formula? → A=PDP⁻¹, P=eigenvector columns, D=diag(eigenvalues).
- Aᵏ in terms of P, D? → PDᵏP⁻¹.
- When does diagonalization fail? → When some eigenvalue has GM<AM (not enough independent eigenvectors).
---

## Lec 14: Diagonalizability, Invariant subspaces
### Key ideas
- 3×3 cases (real eigenvalues):
  1. Three distinct eigenvalues ⇒ three independent eigenvectors ⇒ diagonalizable.
  2. One eigenvalue AM=2, another AM=1: the AM=1 one has GM=1; the repeated one has GM ∈ {1,2}. Diagonalizable **iff** GM=2 (i.e., nullity of A−λI is 2).
  3. One eigenvalue AM=3: diagonalizable iff nullity(A−λI)=3 (only A=λI). Otherwise not.
- Computing GM: GM(λ)=nullity(A−λI)=n−rank(A−λI) (rank–nullity theorem; count free variables in the row-reduced form).
- Example: A=[[1,1,1],[0,1,1],[0,0,1]] (triangular): λ=1 with AM=3. A−I has rank 2 ⇒ nullity 1, eigenvectors k(1,0,0) ⇒ GM=1 ⇒ deficient, **not diagonalizable**.
- Eigenvectors of distinct eigenvalues are independent ⇒ can serve as a basis.
- **Eigenspace / invariant subspace** of λ: {x : Ax=λx} is closed under addition, scalar multiplication and contains 0 ⇒ a subspace. Eigenspace dimension = GM(λ).
  - e.g., A=[[2,1],[1,2]]: eigenspaces are the lines y=x (λ=3) and y=−x (λ=1).
- Complex eigenvalues of real matrices come in conjugate pairs.
### Worked example
A−I = [[0,1,1],[0,0,1],[0,0,0]] ⇒ pivots in 2 columns, one free variable (x₁) ⇒ one eigenvector (1,0,0) for λ=1 repeated 3 times.
### ML connection
- PCA: eigenvectors of the (real symmetric) covariance matrix are the principal components; symmetric matrices are always diagonalizable with orthogonal eigenvectors (next module).
- Eigenspaces are the subspaces a linear model/transformation leaves unrotated — directions of pure scaling.
- Checking rank/nullity (GM) is the practical test for degenerate or collinear features.
### Quick recall
- Condition for diagonalizability? → GM=AM for every eigenvalue (n independent eigenvectors).
- Why do the eigenvectors of one λ form a subspace? → Closed under addition and scaling, contains 0.
- GM of λ from A? → n − rank(A−λI).
---

## Lec 15: Dot Product on Vector Space
### Key ideas
- Plain vector spaces have no notion of length or direction; the inner (dot) product adds both.
- Definition on ℝⁿ: u·v = ⟨u,v⟩ = Σᵢ uᵢvᵢ = uᵀv = vᵀu (a scalar).
- Norm: u·u = Σuᵢ² = ‖u‖² (Pythagoras), so ‖u‖ = √(u·u).
- Properties:
  - Positivity: u·u ≥ 0, and u·u = 0 ⇔ u = 0.
  - Symmetry: u·v = v·u.
  - Linearity: u·(αv + βw) = α(u·v) + β(u·w).
- Orthogonality: u·v = 0 ⇒ u ⊥ v (this is the angle-90° case; the angle formula comes next).
- Inner product turns a vector space into an inner-product space; orthogonality, projections, and symmetric matrices follow from it.
### Worked example
u=(u₁,u₂): u·u = u₁²+u₂² = squared hypotenuse length.
### ML connection
- Similarity between feature vectors, weights·inputs (w·x), and cosine similarity are all dot products.
- ‖w‖² (L2 regularization) and squared-error loss ‖y−ŷ‖² come from u·u.
- Orthogonality (uncorrelated/independent directions) underlies PCA, projections, and least squares.
- Linearity in each argument is what makes gradients of quadratic losses tractable.
### Quick recall
- u·v in matrix form? → uᵀv
- What does u·u give? → ‖u‖², the squared length
- When is u·u = 0? → Only when u = 0
---

## Lec 16: Orthogonality on Vector Space
### Key ideas
- Geometric form of the dot product: u·v = ‖u‖‖v‖ cos φ (φ = angle between u, v). Derived in R² with u = ‖u‖(cos θ, sin θ), v = ‖v‖(cos(θ+φ), sin(θ+φ)) and cos(A−B) identity.
- For nonzero u, v: u·v = 0 ⇔ cos φ = 0 ⇔ φ = 90° ⇒ u ⊥ v.
- Cauchy–Schwarz: |u·v| ≤ ‖u‖‖v‖, equality iff u, v lie along the same line (φ = 0 or π).
- Zero vector is orthogonal to every vector in V (including itself); it is the only vector with u·u = 0.
- Orthogonal complement: W⊥ = { u ∈ V : u·w = 0 ∀ w ∈ W } for a subspace W of an inner product space V.
  - W⊥ is a subspace: contains 0; closed under addition ((u+v)·w = 0); closed under scalar multiples ((αu)·w = 0).
  - W ∩ W⊥ = {0}.
- Four fundamental subspaces of A (m×n real), with orthogonal-complement pairs:

| Space | Lives in | Complement |
|---|---|---|
| Null(A) = {x : Ax = 0} | Rⁿ | Row space = Col(Aᵀ) = Range(Aᵀ) |
| Col(A) = Range(A) | Rᵐ | Null(Aᵀ) |

- Proof sketch: x ∈ Null(A) ⇒ Ax = 0 ⊥ every y ∈ Rᵐ ⇒ 0 = y·Ax = (Aᵀy)·x ⇒ x ⊥ Range(Aᵀ).
- Hence every x ∈ Rⁿ splits into a row-space part + a null-space part.
### ML connection
- cos φ = u·v / (‖u‖‖v‖) is cosine similarity (embeddings, text/document similarity, attention scores).
- Cauchy–Schwarz bounds correlation to [−1, 1] and underlies many norm/kernel inequalities.
- Least squares: the residual is orthogonal to Col(A) (it lies in Null(Aᵀ)); the normal equations come from this.
- Row space / null space split underlies SVD, pseudo-inverse and minimum-norm solutions.
### Quick recall
- Why does u·v = 0 mean orthogonal? → u·v = ‖u‖‖v‖cos φ; for nonzero vectors it vanishes only if φ = 90°.
- What is Null(A)⊥? → The row space Col(Aᵀ).
- When does |u·v| = ‖u‖‖v‖? → When u and v are collinear.
---

## Lec 17: Orthonormal Basis
### Key ideas
- Orthogonal set: uᵢ·uⱼ = 0 for i ≠ j.
- Orthonormal set: vᵢ·vⱼ = δᵢⱼ (0 for i≠j, 1 for i=j), i.e. pairwise orthogonal unit vectors.
- Orthonormal ⇒ linearly independent. Proof: if Σcᵢvᵢ = 0, dot with vⱼ gives cⱼ = 0 for every j.
- So n orthonormal vectors in an n-dim space form an orthonormal basis.
- Basis expansion (Fourier expansion): for b in V, b = Σαᵢvᵢ with αᵢ = b·vᵢ.
  - No row reduction or linear system needed, just dot products.
  - b = Σ (b·vᵢ) vᵢ.
- Parseval's identity: ‖b‖² = Σ (b·vᵢ)² (Pythagoras in the orthonormal basis).
- Fourier series is the same idea with cos, sin as an orthonormal basis of an infinite-dimensional space.
- For a general (non-orthogonal) basis, coefficients require solving Ax = b.
### Worked example
In basis {v₁,v₂}, the coefficient of v₁ in b is b·v₁, with no system to solve.
### ML connection
- PCA expresses data in an orthonormal basis of eigenvectors; coordinates are simple dot products (projections).
- Parseval ⇒ ‖x‖² = Σ squared coordinates, so the variance captured by components adds up.
- Fourier/wavelet features and orthogonal embeddings/initializations rely on orthonormal bases.
- Orthonormal columns make numerical computation stable (QᵀQ = I).
### Quick recall
- Is every orthonormal set independent? → Yes, dot the zero combination with each vector
- Coefficient of vᵢ in b? → αᵢ = b·vᵢ
- Parseval? → ‖b‖² = Σ(b·vᵢ)²
---

## Lec 18: Orthogonal Projections
### Key ideas
- Goal: the component of v along u. Write v = k u + v⊥ with v⊥ ⊥ u.
- Impose (v − ku)·u = 0 ⇒ k = (v·u)/(u·u).
- Orthogonal projection of v onto u: proj_u(v) = [(v·u)/(u·u)] u. For unit u this is (v·u)u.
- Residual v⊥ = v − proj_u(v) is orthogonal to u (the "remainder", like 27 = 5·5 + 2).
- Projection matrix: proj_u(v) = Pv with P = u uᵀ/(uᵀu).
  - uᵀu is a scalar (inner product); uuᵀ is an n×n matrix (outer product).
  - P has rank 1 (columns are multiples of u); its range is span{u}.
  - P is symmetric: Pᵀ = P.
  - P is idempotent: P² = P (projecting twice changes nothing).
- Removing the projection gives two orthogonal vectors (u, v⊥), which motivates Gram-Schmidt.
### Worked example
v=(2,3), u=(1,0): k = 2/1 = 2, proj = (2,0), v⊥ = (0,3).
### ML connection
- Least squares is an orthogonal projection of y onto the column space of X; the residual is ⊥ to the features.
- PCA projects data onto principal directions: z = (x·u)u for unit u, with the reconstruction error as the residual.
- Projection matrices (symmetric, idempotent) appear in the hat matrix H = X(XᵀX)⁻¹Xᵀ.
- Outer products uuᵀ build covariance matrices: Σ = (1/n)Σ xxᵀ (sum of rank-1 terms).
### Quick recall
- Projection of v on u? → (v·u / u·u) u
- Properties of P = uuᵀ/(uᵀu)? → Symmetric, P² = P, rank 1
- Inner vs outer product? → uᵀu is a scalar; uuᵀ is a rank-1 matrix
---

## Lec 19: Construction of Orthogonal Basis
### Key ideas
- Gram-Schmidt: turn a basis u₁,…,u_d of a subspace W into an orthogonal (then orthonormal) basis. Idea: project, subtract the projection, repeat.
- Algorithm:
  - v₁ = u₁
  - v₂ = u₂ − [(u₂·v₁)/(v₁·v₁)] v₁
  - v₃ = u₃ − [(u₃·v₁)/(v₁·v₁)] v₁ − [(u₃·v₂)/(v₂·v₂)] v₂
  - v_d = u_d − Σ_{j<d} [(u_d·vⱼ)/(vⱼ·vⱼ)] vⱼ
- The vᵢ are mutually orthogonal and span{v₁..v_k} = span{u₁..u_k} for each k.
- Normalize: qᵢ = vᵢ/‖vᵢ‖ gives an orthonormal basis.
- QR decomposition: A = [u₁…u_d] = QR.
  - Q has orthonormal columns (QᵀQ = I).
  - R is upper triangular: R_ii = ‖vᵢ‖, R_ij = qᵢ·uⱼ for i<j.
- Orthogonal matrices (QᵀQ = I) preserve lengths and angles: ‖Qx‖ = ‖x‖.
- A vector decomposes uniquely as V = W ⊕ W⊥ (component in W plus component in the orthogonal complement).
### Worked example
u₁=(1,1), u₂=(1,0): v₁=(1,1); v₂ = (1,0) − ½(1,1) = (½,−½); check v₁·v₂ = 0.
### ML connection
- QR is a numerically stable way to solve least squares (Rβ = Qᵀy) instead of normal equations.
- Orthogonalizing correlated features decorrelates them (e.g. Gram-Schmidt on regression predictors).
- QR iterations underlie eigenvalue computation (used in PCA/SVD).
- Orthogonal weight matrices preserve norms, which helps against exploding/vanishing gradients in deep or recurrent nets.
### Quick recall
- Gram-Schmidt in one line? → Subtract from each uₖ its projections onto the earlier vⱼ
- Shape of Q and R in A = QR? → Q has orthonormal columns; R is upper triangular
- Do orthogonal matrices change length? → No, ‖Qx‖ = ‖x‖
---

## Lec 20: Approximating a vector in any given subspace
### Key ideas
- V = Rᵏ, W a d-dim subspace. Orthonormal basis of W (u₁..u_d) ∪ orthonormal basis of W⊥ (k−d vectors) = orthonormal basis of V. So dim W + dim W⊥ = k.
- Any x ∈ V expands uniquely: x = x_W + x_W⊥, with
  - x_W = Σᵢ₌₁ᵈ (x·uᵢ) uᵢ (orthogonal projection onto W)
  - x_W⊥ = Σⱼ₌d₊₁ᵏ (x·uⱼ⊥) uⱼ⊥
- Uniqueness: if x = x_W + x_W⊥ = x'_W + x'_W⊥, then x_W − x'_W = x'_W⊥ − x_W⊥ lies in W ∩ W⊥ = {0}.
- Pythagoras: ‖x‖² = ‖x_W‖² + ‖x_W⊥‖² (cross terms vanish by orthogonality).
- Best approximation: for w ∈ W, with orthonormal basis,
  - ‖x − w‖² = ‖x‖² − Σⱼ(x·uⱼ)² + Σⱼ (x·uⱼ − w·uⱼ)²
  - minimised iff w·uⱼ = x·uⱼ ∀ j, i.e. w = x_W.
- Result: the best (least squared error) approximation of x in subspace W is its orthogonal projection onto W; if x ∈ W, the error is 0.
- Error vector x − x_W = x_W⊥ is orthogonal to W.
### Worked example
- x = (2,3), W = span{(1,0)}, W⊥ = span{(0,1)}: x = 2(1,0) + 3(0,1); x_W = (2,0), best approximation of x in W.
### ML connection
- Least squares regression = projecting y onto the column space of X; residual ⊥ Col(X).
- PCA / low-rank approximation: best k-dimensional subspace approximation keeps projections onto top eigen/singular directions (Eckart–Young via SVD).
- Orthonormal bases make coefficients just dot products, x·uᵢ (no linear solve), as in Fourier/PCA coordinates.
- Variance decomposition ‖x‖² = ‖x_W‖² + ‖x_W⊥‖² underlies "variance explained" in PCA.
### Quick recall
- Best approximation of x in W? → x_W = Σ (x·uᵢ)uᵢ, the orthogonal projection.
- Why is the split x_W + x_W⊥ unique? → W ∩ W⊥ = {0}.
- Pythagoras for the split? → ‖x‖² = ‖x_W‖² + ‖x_W⊥‖².
---

## Lec 21: Real Symmetric Matrices
### Key ideas
- Real symmetric matrix (RSM): all entries real and Aᵀ = A.
- Symmetric linear map T: V→V on an inner-product space: ⟨Tu, v⟩ = ⟨u, Tv⟩. For T(x)=Ax: (Au)·v = uᵀAᵀv = uᵀAv = u·(Av) when A = Aᵀ.
- **Property 1: eigenvalues are real.** (Contrast: 90° rotation [[0,1],[−1,0]] has λ = ±i.)
  - Proof sketch: Au = λu ⇒ λ‖u‖² = uᵀĀū-type argument using Aᵀ = A gives λ‖u‖² = λ̄‖u‖² ⇒ (λ−λ̄)‖u‖² = 0 ⇒ λ = λ̄.
- **Property 2: eigenvectors for distinct eigenvalues are orthogonal.**
  - Au = λu, Av = μv, λ≠μ: λ(u·v) = (Au)·v = u·(Av) = μ(u·v) ⇒ (λ−μ)(u·v) = 0 ⇒ u·v = 0.
  - Normalizing gives an orthonormal eigenbasis.
- **Property 3 (Spectral theorem): every RSM is orthogonally diagonalizable**: A = QDQᵀ, Qᵀ = Q⁻¹, columns of Q orthonormal eigenvectors, D = diag(λ₁…λₙ).
- Geometric action: Ax = λ₁u₁(u₁ᵀx) + λ₂u₂(u₂ᵀx) + … = project x on orthogonal directions, then scale each projection by λᵢ.
- Spectral (sum) form: A = Σᵢ λᵢ uᵢuᵢᵀ — sum of n rank-one n×n matrices (uᵢuᵢᵀ = projection onto uᵢ).
- Projection matrices are symmetric: P = [[1,0],[0,0]] has λ=1 (eigvec e₁), λ=0 (eigvec e₂).
- Definiteness (PD, PSD, ND, NSD, indefinite) comes later with Hessians/optimization.
### Worked example
A = [[2,1],[1,2]]: λ=3, u=(1,1); λ=1, v=(1,−1); u·v = 0. A = Q diag(3,1) Qᵀ with Q = (1/√2)[[1,1],[1,−1]].
### ML connection
- Covariance matrix and Gram matrix (XᵀX) are real symmetric ⇒ real eigenvalues, orthonormal eigenvectors; this is the basis of PCA.
- Hessians of loss functions are symmetric; their eigenvalues describe curvature (convexity, saddle points).
- Spectral form A = Σλᵢuᵢuᵢᵀ underlies low-rank approximation and kernel/graph-Laplacian methods.
- Orthonormal eigenbases make coordinate changes trivial (Q⁻¹ = Qᵀ), numerically stable.
### Quick recall
- Why are RSM eigenvalues real? → λ‖u‖² = λ̄‖u‖² using Aᵀ=A, so λ=λ̄.
- Eigenvectors of distinct eigenvalues of RSM? → Orthogonal.
- Spectral decomposition? → A = QDQᵀ = Σ λᵢuᵢuᵢᵀ with orthonormal uᵢ.
---

## Lec 22: Least Square Fitting and Pseudo Inverse - 1
### Key ideas
- Ax = b with A m×n: solvable iff b ∈ Col(A). Overdetermined/noisy data usually gives b ∉ Col(A) ⇒ no exact solution.
- Instead find x† minimizing ‖b − Ax‖² (least-squares solution).
- Geometry: Ax† = b̂ = orthogonal projection of b onto Col(A) (best approximation theorem).
- Residual b − Ax† ⊥ Col(A): for all y, (Ay)·(b − Ax†) = 0 ⇒ yᵀ(Aᵀb − AᵀAx†) = 0 ∀y ⇒ **normal equations** AᵀAx† = Aᵀb.
- If A has full column rank (rank n), AᵀA is invertible:
  - x† = (AᵀA)⁻¹Aᵀ b = A†b, with **pseudo-inverse A† = (AᵀA)⁻¹Aᵀ** (left inverse: A†A = I).
  - Projection matrix onto Col(A): P = A(AᵀA)⁻¹Aᵀ, b̂ = Pb.
- Link to 1-D projection: proj of v on u = u(uᵀu)⁻¹uᵀv — same formula with A having one column.
- Invertible square A: A† = A⁻¹ (consistent).
- Assumption so far: rank(AᵀA) = rank(A) = n (full column rank); the wide/rank-deficient case is treated next.
### Worked example
2x₁+x₂=3 and 2x₁+x₂=4 (columns (2,2),(1,1) span a line; lines parallel, no solution). With b=(4,3) ∉ span{(1,1)}, no exact x; use projection of b onto the line.
### ML connection
- This is linear (and polynomial) regression: X w ≈ y with more data points than parameters; ŵ = (XᵀX)⁻¹Xᵀy.
- Predictions ŷ = Xŵ are the projection of y onto the span of feature columns; residual ⊥ features.
- Same result will reappear via matrix calculus (minimizing ‖y−Xw‖²).
- Failure when XᵀX is singular (collinear features) motivates regularization (ridge) and SVD-based pseudo-inverse.
### Quick recall
- Normal equations? → AᵀAx = Aᵀb.
- Pseudo-inverse for full column rank? → A† = (AᵀA)⁻¹Aᵀ.
- What is Ax†? → Orthogonal projection of b onto Col(A).
---

## Lec 23: Least Square Fitting and Pseudo Inverse - 2
### Key ideas
- Line fitting x₂ = c + m x₁ to data points gives Ax = b with columns [1, x₁] and unknowns (c, m); inconsistent when points are not collinear.
- Least-squares line: x† = (AᵀA)⁻¹Aᵀb; fitted values ŷ = Ax†; error vector e = b − ŷ, ‖e‖² is the minimum possible squared error.
- **Tall matrix** (m>n, rank n, more data than parameters): AᵀA invertible, A† = (AᵀA)⁻¹Aᵀ, A A† = P (projection onto Col(A)), A†A = I.
- **Wide matrix** (m<n, rank m, fewer data than unknowns): Col(A) = ℝᵐ so b ∈ Col(A) always; AᵀA (n×n) has rank m < n ⇒ singular, but AAᵀ (m×m) is invertible.
  - Projection onto Col(A) is I; A·[Aᵀ(AAᵀ)⁻¹] = I ⇒ **A† = Aᵀ(AAᵀ)⁻¹** (right inverse).
  - Infinitely many exact solutions; x = A†b is one of them (the minimum-norm one).
### Worked example
Points (1,1), (1,−1), (0,1): A = [[1,1],[1,1],[1,0]] (columns: 1s, x₁), b=(1,−1,1).
AᵀA = [[3,2],[2,2]], (AᵀA)⁻¹ = ½[[2,−2],[−2,3]], Aᵀb = (1,0) ⇒ (c,m) = (1,−1); line ŷ = 1 − x; ŷ=(0,0,1), e=(1,−1,0), ‖e‖² = 2 (minimal).
### ML connection
- Linear regression with intercept: design matrix has a column of ones; (c,m) are bias and weight.
- Polynomial regression uses the same machinery with columns 1, x, x², …
- Wide case = more features than samples (p > n): underdetermined, exact fit possible; minimum-norm solution relates to regularization/overparameterized models.
- Residual orthogonality to features is the geometric statement of the normal equations.
### Quick recall
- Pseudo-inverse for full column rank (tall)? → (AᵀA)⁻¹Aᵀ.
- Pseudo-inverse for full row rank (wide)? → Aᵀ(AAᵀ)⁻¹.
- Why does AᵀA fail for wide A? → rank ≤ m < n, so singular.
---

## Lec 24: Principal Component Analysis (PCA)
### Key ideas
- Background: real symmetric A (n×n) is orthogonally diagonalizable: PᵀAP = D, P orthonormal eigenvectors (distinct eigenvalues ⇒ orthogonal eigenvectors; repeated ones can be orthogonalised by Gram–Schmidt).
- Motivation: real data (images, features) is highly redundant/correlated; keep the few directions that carry most information, i.e. compression / a better basis.
- Data: N observations x₁..x_N ∈ Rᵖ (p features), matrix p×N.
- Mean m = (1/N) Σ xₖ; mean-centre: x̂ₖ = xₖ − m; B = [x̂₁ … x̂_N] (p×N).
- Covariance matrix S = (1/(N−1)) B Bᵀ: real symmetric, positive semidefinite (λ ≥ 0).
- Total variance = trace(S) = Σ λᵢ.
- PCA: order λ₁ ≥ λ₂ ≥ … ≥ λₚ ≥ 0 with unit eigenvectors u₁..uₚ (principal directions). With P = [u₁…uₚ], PᵀSP = D = diag(λᵢ).
- Principal component scores: uᵢᵀx̂; the fraction of variance captured by the i-th PC = λᵢ / Σλ.
- Keep top r components; error ≈ 1 − (λ₁+…+λᵣ)/Σλ.
### Worked example
- Data (1,2,1), (4,2,3), (7,8,1), (8,4,5): mean (5,4,5); S = [[10,6,0],[6,8,−8],[0,−8,32]].
- 3-band example: λ = 7614.23, 427.63, 98.10, total 8139.66. PC1 captures 93.5%, PC2 5.3%, PC3 1.2%; using PC1 alone gives 6.5% error.
### ML connection
- Dimensionality reduction/feature extraction: project onto top-r eigenvectors of the covariance matrix.
- Decorrelates features (D diagonal) and removes redundancy; used in image compression (e.g. 224 satellite bands reduced to ~15).
- Preprocessing (always mean-centre; often scale) before regression/classification; noise reduction and visualisation.
- Eigendecomposition of S is equivalent to SVD of B; this leads to SVD.
### Quick recall
- Why mean-centre? → Centres data at the origin so BBᵀ/(N−1) measures covariance.
- Variance captured by PC i? → λᵢ / trace(S).
- Which matrix do we eigendecompose in PCA? → Covariance S = BBᵀ/(N−1), symmetric PSD.
---

## Lec 25: Singular Value Decomposition (SVD)
### Key ideas
- Motivation: factor a complicated object into simple pieces (like polynomials into degree 1–2 factors; LU, QR). RSM diagonalizes as A = QDQᵀ; SVD does the analogue for any m×n matrix.
- **SVD:** A = UΣVᵀ, U (m×m) orthogonal (UᵀU=I), V (n×n) orthogonal, Σ (m×n) has the shape of A: diagonal block diag(σ₁…σᵣ) padded with zeros, r = rank(A).
- Singular values ordered σ₁ ≥ σ₂ ≥ … ≥ σᵣ > 0. Columns of U = left singular vectors (ℝᵐ); columns of V = right singular vectors (ℝⁿ).
- A itself has no eigenvalues if non-square, so use the symmetric "cousins" AᵀA (n×n) and AAᵀ (m×m): σᵢ = √λᵢ(AᵀA); both share nonzero eigenvalues.
- Construction: v₁…vₙ = orthonormal eigenvectors of AᵀA (eigenvalues descending); Avᵢ = σᵢuᵢ, uᵢ = Avᵢ/σᵢ (orthonormal, basis of Col A); extend u's to an orthonormal basis of ℝᵐ. Then AV = UΣ ⇒ A = UΣVᵀ.
- Action: A maps vᵢ → σᵢuᵢ (stretch); v_{r+1..n} (null space) → 0.
- Four fundamental subspaces: v₁..vᵣ = Row(A); v_{r+1..n} = Null(A); u₁..uᵣ = Col(A); u_{r+1..m} = Null(Aᵀ).
- Generalized (pseudo) inverse: A† = VΣ⁺Uᵀ (invert nonzero σᵢ); gives least-squares solution x = A†b even when A is non-square/rank-deficient.
- Relation to PCA: both use ordered eigen-information of symmetric matrices; keep top σ's/directions for compression.
### Worked example
A = [[4,11,14],[8,7,−2]]: AᵀA = [[80,100,40],[100,170,140],[40,140,200]], eigenvalues 360, 90, 0 ⇒ σ₁ = 6√10, σ₂ = 3√10. v₁ = (1,2,2)/3, v₂ = (−2,−1,2)/3; u₁ = (3,1)/√10, u₂ = (1,−3)/√10.
### ML connection
- PCA via SVD of the centered data matrix: right singular vectors = principal directions, σᵢ²/(n−1) = variances.
- Truncated SVD (keep top k σ) gives best rank-k approximation: dimensionality reduction, image/data compression, latent semantic analysis, recommender systems.
- Pseudo-inverse via SVD solves least-squares/linear regression robustly when XᵀX is singular or ill-conditioned.
- Condition number σ₁/σᵣ and singular spectra diagnose numerical stability and effective rank of weight matrices.
### Quick recall
- Shapes in A = UΣVᵀ for A m×n? → U m×m, Σ m×n, V n×n.
- How are σᵢ obtained? → σᵢ = √(eigenvalues of AᵀA).
- Which subspace do u₁..uᵣ span? → Col(A).
---

## Lec 26: Singular Value Decomposition (SVD) Interpretation
### Key ideas
- SVD: A = UΣVᵀ for any m×n real matrix; U (m×m) and V (n×n) orthogonal, Σ (m×n) with singular values σ₁ ≥ σ₂ ≥ … ≥ σᵣ > 0 on its diagonal (r = rank A).
- Columns of V = orthonormal eigenvectors of AᵀA; columns of U = orthonormal eigenvectors of AAᵀ; σᵢ = √(eigenvalue of AᵀA).
- Comparison with eigendecomposition:
  | | Symmetric/diagonalizable | SVD |
  |---|---|---|
  | Form | A = PDP⁻¹ (= PDPᵀ if symmetric) | A = UΣVᵀ |
  | Matrices | one P | two orthogonal U, V |
  | Middle | diagonal D | rectangular diagonal Σ |
  | Maps | ℝⁿ→ℝⁿ | ℝⁿ→ℝᵐ |
  Vᵀ plays the role of P⁻¹ (orthogonal ⇒ inverse = transpose).
- Symmetric case: Ax = λ₁(u·x)u + λ₂(v·x)v, i.e. project onto orthonormal eigen-directions, then scale.
- Geometry of Ax = U Σ Vᵀx = b:
  1. Vᵀx: rotation (length preserved) in ℝⁿ
  2. Σ: uneven scaling by σ₁,…,σᵣ (and embedding/dropping dimensions ℝⁿ→ℝᵐ)
  3. U: another rotation in ℝᵐ
- Action ellipse: unit circle in ℝ² → ellipse in ℝ³ (for 3×2 rank-2 A) with semi-axes σ₁u₁ and σ₂u₂; σ₃ = 0 since rank is 2.
- Basis expansion (outer-product form): A = Σᵢ₌₁ʳ σᵢ uᵢvᵢᵀ.
  - uᵢvᵢᵀ is an m×n outer product, always rank 1 (inner product uᵀv is a scalar; outer product is a matrix).
  - The rank-1 matrices uᵢvᵢᵀ are linearly independent; A is a linear combination with the σᵢ as coefficients (like writing ₹10 as ten ₹1 notes).
  - Analogue of A = λ₁uuᵀ + λ₂vvᵀ for symmetric A.
- SVD exists for every matrix (tall, wide, square).
### Worked example
u=(2,3)ᵀ, v=(1,4,5)ᵀ: uvᵀ = [[2,8,10],[3,12,15]] — every column is a multiple of u, so rank 1.
### ML connection
- A = Σσᵢuᵢvᵢᵀ is the basis for low-rank approximation: keep the top k terms to compress a data matrix (PCA, image compression, latent semantic analysis).
- Orthogonal U, V preserve lengths; all distortion lives in Σ, so large σᵢ mark the directions carrying most information/variance.
- A data matrix X (samples×features) maps feature space to sample space; SVD of X gives principal directions (V) and scores (UΣ).
- Rank-1 sums underlie matrix factorization in recommender systems.
### Quick recall
- Geometric action of A = UΣVᵀ? → rotate, scale unevenly, rotate.
- Rank of uvᵀ for nonzero u, v? → 1.
- What are V and U columns? → Eigenvectors of AᵀA and AAᵀ respectively.
- SVD as basis expansion? → A = Σᵢ σᵢ uᵢvᵢᵀ, rank-1 basis matrices with σᵢ as coefficients.
---

## Lec 27: Support Vector Machine (SVM)
### Key ideas
- SVM: supervised learning method for two-class data; find a linear hyperplane separating class 1 from class 2.
- Many separating hyperplanes may exist (or none); choose the one with maximum margin (gap) so classification is robust to noise/implementation error. Also called "training linear machines with margins".
- Support vectors: the data points of each class closest to the boundary; they alone define the margin. If the gap between closest points is d, the boundary lies midway (d/2 each side).
- Not linearly separable data: map to higher dimension, ℝⁿ → ℝᵖ with p > n (opposite of PCA, which projects ℝⁿ → ℝᵏ, k ≪ n). Analogy: spot a house by flying above the city.
- Kernel methods / kernel trick: implicit mapping to higher-dimensional feature space; choice of kernel is critical and needs experience.
- SVM is also related to regression models.
### Worked example
1-D data: class 1 = {±0.5, ±1}, class 2 = {±2, ±3, ±4}; no single threshold separates them. Map x ↦ (x, x²): class 1 lands at heights 0.25, 1; class 2 at heights ≥ 4. The line x₂ = 2.5 (i.e. x₂ − 2.5 = 0) separates them with margin 1.5 each side.
### ML connection
- Classic linear classifier maximizing margin; relies on geometry (hyperplanes, distances) from linear algebra.
- Kernels (polynomial, RBF) let linear methods learn nonlinear decision boundaries; also used in kernel ridge regression, kernel PCA.
- Only support vectors determine the model, giving a compact, robust decision rule.
- Contrast: PCA reduces dimension; SVM/kernels raise it to gain separability.
### Quick recall
- What are support vectors? → Points closest to the decision boundary that define the margin.
- Why map to higher dimension? → Non-separable data can become linearly separable.
- Which map separates the 1-D example? → x ↦ (x, x²).
---

## Lec 28: Consolidating Week 1 to Week 4
### Key ideas
- Field is needed to define a vector space (operations are elementwise on field elements); ℤ₆ is not a field (ℤₙ is a field only for prime n).
- Tabulated data (rows = samples, columns = features) → vectors → geometry and linear transformations, which preserve the information in the data.
- Linear independence / basis / dimension ↔ independent vs redundant features; removing redundancy cuts computation. Correlated features are handled properly in probability/statistics.
- Rank–nullity theorem: for A (m×n) representing T: ℝⁿ→ℝᵐ, rank(A) + nullity(A) = n (dim of domain).
  - rank = dim range (column space) = number of pivot variables in RREF
  - nullity = dim null space = number of free variables
  - Example: 5×7 with 3 pivots → rank 3, nullity 4, total 7 columns.
- Fundamental subspaces: Null(A) ⊥ Row(A) = Range(Aᵀ) in ℝⁿ; Null(Aᵀ) ⊥ Range(A) in ℝᵐ. Dimensions of orthogonal complements add to ambient dimension ⇒ nullity(A) + rank(Aᵀ) = n = nullity(A) + rank(A) ⇒ rank(A) = rank(Aᵀ).
- Rank = number of independent features in the data.
- Diagonalizability is desirable: fewer computations; Aᵏ = PDᵏP⁻¹ needs only powering n diagonal entries. In covariance matrix, diagonal = variances, off-diagonal = covariances; diagonal covariance ⇒ uncorrelated (linearly) features.
- Orthogonality simplifies: with orthonormal columns, coefficients are just dot products, b = Σ (b·aᵢ)aᵢ (no linear system to solve); orthogonal Q has Q⁻¹ = Qᵀ; orthogonal maps are isometries (preserve length, angles, shape).
- SVD/PCA = compression via low-rank approximation (keep r significant components). Limitations: linear only (fail on nonlinear structure), computationally expensive; SVM depends heavily on kernel choice.
### ML connection
- Rank of the data matrix tells the true number of independent features; low-rank structure justifies dimensionality reduction.
- Linear transformations (rotation, shear, reflection) re-express data to reveal structure.
- Decorrelating features (diagonalizing covariance, PCA) and orthonormal bases make learning/computation cheaper and stabler.
- Compression of e.g. 100000×10000 data to a ~1000-dim subspace via SVD/PCA.
### Quick recall
- Rank–nullity? → rank(A) + nullity(A) = number of columns.
- Why rank(A) = rank(Aᵀ)? → Complement dimensions give nullity + rank(A) = nullity + rank(Aᵀ) = n.
- Why is Aᵏ cheap when diagonalizable? → Aᵏ = PDᵏP⁻¹, only scalar powers of diagonal entries.
- Limitation of PCA/SVD? → Only capture linear structure.
---

## Lec 29: Introduction to Probability - 1
### Key ideas
- Purpose: quantify uncertainty and make decisions under uncertainty.
- Random experiment: experiment with a known set of possible outcomes (more than one), but the outcome of a given trial cannot be predicted in advance.
- Sample space Ω (or S): set of all possible outcomes. Examples:
  | Experiment | Ω |
  |---|---|
  | coin toss | {H, T} |
  | six-face die | {1,…,6} |
  | dart on interval | [a, b] |
  | bulb lifetime (hours) | {t : t ≥ 0} |
- Outcome: an element of Ω (atomic event/singleton).
- Event: a subset of Ω of interest, to which a probability in [0,1] is assigned (formal treatment needs σ-algebra; skipped).
- Number of subsets of Ω: 2^|Ω| (die: 2⁶ = 64, including ∅ and Ω); only events of interest (e.g. A = {1,3,5} odd, B = {2,4,6} even) get probabilities.
- Set theory ↔ probability language:
  | Set theory | Probability |
  |---|---|
  | universal set | sample space |
  | subset | event |
  | element / singleton | outcome (atomic event) |
  | disjoint sets (A∩B = ∅) | disjoint (mutually exclusive) events, P(A∩B) = P(∅) = 0 |
- Union A∪B = in A or B; intersection A∩B = in both; complement of A = in Ω but not A.
### Worked example
Die, Ω = {1,…,6}: A = "odd" = {1,3,5}, B = "even" = {2,4,6}; of 64 subsets only A and B are events of interest; A∩B = ∅.
### ML connection
- Classification and prediction are uncertain; error rates and predicted class probabilities are probabilities of events.
- Data are modeled as outcomes of random experiments; the sample space is the space of possible data/labels.
- Events like "classifier outputs class k" or "loss exceeds threshold" are subsets of the sample space.
### Quick recall
- Define a random experiment. → Known set of outcomes, unpredictable result of a single trial.
- How many events can a sample space of size n have as subsets? → 2ⁿ.
- Event vs outcome? → Outcome is an element of Ω; event is a subset of Ω.
---

## Lec 30: Introduction to Probability - 2
### Key ideas
- Mutually exclusive (disjoint) collection A₁,…,Aₙ: Aᵢ ∩ Aⱼ = ∅ for i ≠ j.
- Collectively exhaustive: A₁ ∪ … ∪ Aₙ = Ω.
- Partition: both mutually exclusive and collectively exhaustive (key for Bayes' theorem / total probability).
- Relative-frequency definition: P(A) = lim_{n→∞} (number of times A occurs in n trials)/n; fails for uncountable Ω (e.g. P(0.5) on [0,1]), handled later via random variables.
- Probability measure P: function mapping events to real numbers in [0,1].
- Axioms:
  1. P(A) ≥ 0
  2. P(Ω) = 1
  3. For mutually exclusive A₁,…,Aₙ: P(∪Aᵢ) = Σ P(Aᵢ)
- Consequences:
  - P(∅) = 0 (from P(Ω ∪ ∅) = P(Ω) + P(∅)); ∅ is the impossible event.
  - P(Aᶜ) = 1 − P(A) (A and Aᶜ form a partition); Aᶜ is also an event.
  - P(A∪B) = P(A) + P(B) − P(A∩B) (inclusion–exclusion).
  - A ⊆ B ⇒ P(A) ≤ P(B); hence 0 ≤ P(A) ≤ 1.
  - Mutually exclusive events cannot occur together: P(A∩B) = 0 (e.g. dead and alive).
- P(Ω) = 1 means some outcome of Ω always occurs; it does not mean any single outcome has probability 1.
### ML connection
- Kolmogorov axioms underlie every probabilistic model (naive Bayes, logistic regression outputs, softmax probabilities summing to 1).
- Partitions of the class labels / hypotheses are used in the law of total probability and Bayes' theorem (posterior inference).
- P(Aᶜ) = 1 − P(A) is used for error rate = 1 − accuracy.
- Relative frequency is how probabilities are estimated from data (empirical frequencies, maximum likelihood).
### Quick recall
- Three axioms? → Non-negativity, P(Ω) = 1, additivity for disjoint events.
- P(A∪B)? → P(A) + P(B) − P(A∩B).
- What is a partition? → Pairwise disjoint sets whose union is Ω.
- P(Aᶜ)? → 1 − P(A).
---

## Lec 31: Mutually Exclusive Events, Independent Events and Conditional Probability
### Key ideas
- Impossible event ∅: P(∅) = 0. Converse is false: P(A) = 0 does not imply A = ∅ (continuous case: P({a}) = length 0 in [0,1], yet the point can occur). All impossible events have probability 0, but not all probability-0 events are impossible.
- Mutually exclusive (disjoint): A ∩ B = ∅, so P(A ∩ B) = 0. Occurrence of one gives complete information (the other did not occur).
- Independent events: occurrence of one gives no information about the other; P(A ∩ B) = P(A)P(B).
- Conditional probability: P(A|B) = P(A ∩ B)/P(B), P(B) > 0. Sample space shrinks from Ω to B. Likewise P(B|A) = P(A ∩ B)/P(A).
- Prior: P(A), P(B) (fixed once events/sample space are fixed). Posterior: P(A|B), P(B|A) (update after observing the other event).
- Independence ⇔ posterior = prior: P(A|B) = P(A), P(B|A) = P(B).
- Spectrum: mutually exclusive (full update) — partial update (conditional) — independent (no update).
- Next: multiple causes of one effect leads to the law of total probability, then Bayes' theorem.
### Worked example
- Die: A = {1,3,5}, B = {2,4,6} are mutually exclusive; two coin tosses are independent (first toss gives no info on the second).
### ML connection
- Posterior P(class | features) is exactly the quantity classifiers estimate (Bayesian classification, Naive Bayes, logistic regression outputs).
- Independence assumption: P(x₁,…,x_n | y) = ΠP(xᵢ|y) in Naive Bayes; i.i.d. data assumption gives likelihood = product.
- Prior vs posterior is the core of Bayesian learning (updating beliefs with data).
### Quick recall
- Formula for P(A|B)? → P(A ∩ B)/P(B).
- Mutually exclusive vs independent? → Exclusive: P(A∩B) = 0; independent: P(A∩B) = P(A)P(B). (Exclusive events with positive probabilities are never independent.)
- Is P(A) = 0 ⇒ A = ∅? → No; only the reverse holds.
---

## Lec 32: Total Probability Theorem and Bayes' Theorem
### Key ideas
- Partition: A₁,…,Aₙ mutually exclusive (Aᵢ∩Aⱼ=∅, i≠j) and collectively exhaustive (∪Aᵢ = Ω). A and Aᶜ always form a partition.
- Total probability (causes → effect): B = ∪(B∩Aᵢ), disjoint pieces, so by axiom 3
  P(B) = Σᵢ P(B∩Aᵢ) = Σᵢ P(B|Aᵢ) P(Aᵢ)
- Two-event case: P(B) = P(B|A)P(A) + P(B|Aᶜ)P(Aᶜ).
- Bayes' theorem (effect → cause, reverses the conditioning):
  P(Aᵢ|B) = P(B|Aᵢ)P(Aᵢ) / P(B) = P(B|Aᵢ)P(Aᵢ) / Σⱼ P(B|Aⱼ)P(Aⱼ)
- Terminology: P(Aᵢ) = prior, P(B|Aᵢ) = likelihood, P(B) = evidence (normaliser), P(Aᵢ|B) = posterior.
- Posterior ∝ likelihood × prior; Σᵢ P(Aᵢ|B) = 1.
- Intuition for total probability: slice B through every layer of a "cake" (the partition) and add the slices.
### Worked example
Late to work (B) due to waking late/traffic/vehicle (A₁,A₂,A₃, plus "other"): P(B)=Σ P(B|Aᵢ)P(Aᵢ). Given that I was late, P(traffic|late) = P(late|traffic)P(traffic)/P(late).
### ML connection
- Bayes' rule is the basis of Bayesian classifiers: P(class|features) ∝ P(features|class)P(class) (Naive Bayes, generative models, LDA/QDA).
- Classes form a partition; the denominator is the total-probability sum over classes (softmax-like normalisation).
- Bayesian inference: posterior over parameters θ ∝ likelihood × prior; MAP vs MLE.
- Medical-test / spam-filter style problems: prior base rates strongly change the posterior.
### Quick recall
- What two conditions define a partition? → Mutually exclusive and collectively exhaustive.
- Write P(B) via a partition. → Σ P(B|Aᵢ)P(Aᵢ).
- What does Bayes' theorem compute? → P(cause|effect) from P(effect|cause) and priors.
---

## Lec 33: Probability - A Measure Theoretic Insight
### Key ideas
- Probability space (Ω, 𝓑, P): sample space, σ-algebra of events, probability measure. It is a measure space with P(Ω)=1.
- Measure = abstraction of "size": if an object is broken into pieces, sizes of pieces add to the size of the whole.
- σ-algebra 𝓑 over Ω (collection of "allowed pieces"):
  1. ∅ ∈ 𝓑
  2. A ∈ 𝓑 ⇒ Aᶜ ∈ 𝓑 (closed under complement)
  3. A₁,A₂,… ∈ 𝓑 ⇒ ∪ᵢAᵢ ∈ 𝓑 (closed under countable union)
- Consequences: Ω ∈ 𝓑; by De Morgan, also closed under (countable) intersection, set difference, symmetric difference.
- Measure μ: 𝓑 → ℝ with
  1. μ(A) ≥ 0
  2. μ(∅) = 0
  3. Countable additivity: Aᵢ disjoint ⇒ μ(∪Aᵢ) = Σ μ(Aᵢ)
- (Ω, 𝓑, μ) = measure space; if μ(Ω)=1, μ = P is a probability measure.
- Hence: P(A) ≥ 0, P(∅)=0, P(Aᶜ) = 1 − P(A) (since P(A)+P(Aᶜ)=P(Ω)=1), so 0 ≤ P(A) ≤ 1.
- Probability is only defined on elements of 𝓑 (events), not necessarily all subsets (matters for continuous Ω).
- Trivial σ-algebra: {∅, Ω}.
### Worked example
Ω={1,2,3,4}, generated by A={1}, B={2}, C={3,4}: 𝓑 = {∅, {1}, {2}, {3,4}, {1,2}, {2,3,4}, {1,3,4}, Ω} (add complements and unions).
### ML connection
- Random variables are maps between measure spaces; P(X∈S) exists only if the pre-image X⁻¹(S) is an event in 𝓑.
- Underpins rigorous definitions of PMF/PDF, expectation, and the likelihood functions used in ML.
- The probability axioms (non-negativity, normalisation, additivity) are exactly what valid model outputs (e.g. softmax) must satisfy.
### Quick recall
- Three σ-algebra properties? → Contains ∅; closed under complement; closed under countable union.
- What extra condition makes a measure a probability measure? → P(Ω)=1.
- Why is P(Aᶜ)=1−P(A)? → Additivity of disjoint A, Aᶜ with P(Ω)=1.
---

## Lec 34: Random Experiment and Random Variables
### Key ideas
- Random variable (RV) X: a function X: Ω → ℝ assigning a real number ("reward") to each outcome ω of a random experiment.
- It converts non-numeric outcomes (H/T, faces, etc.) into numbers so we can compute probabilities of values, sums, means, etc.
- Range of X = set of values it can take. Different RVs can be defined on the same Ω (e.g. X(H)=1,X(T)=0 or the reverse).
- Examples:
  | Experiment | X | Range |
  |---|---|---|
  | Toss coin once | # heads | {0,1} |
  | Toss coin 3 times | # tails | {0,1,2,3} |
  | Roll die | # dots | {1,…,6} |
  | Cars at a signal in interval | count | {0,1,2,…} |
  | Waiting time at station | time t | interval (continuous) |
- Mapping can be one-to-one (coin once, die) or many-to-one (3 tosses: HHT, HTH, THH all → 1 tail); many-to-one loses information about sequence/order (like an AND gate output 0).
- Discrete RV: range finite or countably infinite. Continuous RV: range is an interval (uncountable).
- Sample space for 3 tosses is the Cartesian product {H,T}³ (8 outcomes).
### Worked example
3 tosses, X = #tails: X⁻¹(1) = {HHT, HTH, THH}; X⁻¹(0)={HHH}; X⁻¹(3)={TTT}.
### ML connection
- Features and labels are random variables: X (features), Y (class label/target); a data point is a realisation.
- Encoding categorical outcomes as numbers (win=1/loss=0, one-hot) is exactly defining a RV.
- Many-to-one mapping = feature compression/loss of information (e.g. aggregating sequences into counts, hashing, pooling).
- Discrete vs continuous RV distinguishes classification vs regression targets.
### Quick recall
- Formal definition of a RV? → A map X: Ω → ℝ.
- Is "# tails in 3 tosses" one-to-one? → No, many-to-one (order is lost).
- Discrete vs continuous RV? → Finite/countable range vs interval range.
---

## Lec 35: Discrete Random Variables and Probability Mass Function (PMF)
### Key ideas
- After mapping, we work with probability of X taking values, not of outcomes:
  P(X = xᵢ) = Σ_{ω : X(ω)=xᵢ} P(ω)  (outcomes mapping to the same value are mutually exclusive, so add).
- PMF: pₓ(xᵢ) = P(X = xᵢ) = probability mass concentrated at xᵢ.
- Properties:
  - 0 ≤ pₓ(xᵢ) ≤ 1
  - Σᵢ pₓ(xᵢ) = 1 (finite n, or i=1..∞ for countably infinite)
  - For an event A: P(X∈A) = Σ_{xᵢ∈A} pₓ(xᵢ)
- Bernoulli(p): one trial with two outcomes (success=1, failure=0).
  pₓ(1)=p, pₓ(0)=1−p. Notation X ~ Bernoulli(p).
- Bernoulli trial = random experiment with exactly two outcomes (H/T, yes/no, true/false, 1/0).
- Questions that follow from repeating trials:
  1. P(k successes in n trials) → binomial (next lecture)
  2. P(first success at k-th trial) → geometric
### Worked example
Fair die, pₓ(x)=1/6 for x=1..6, A = odd numbers: P(A)=pₓ(1)+pₓ(3)+pₓ(5) = 3/6 = 1/2.
### ML connection
- A classifier's output over K classes is a PMF over a discrete label (softmax output sums to 1).
- Bernoulli(p) models binary labels; logistic regression predicts p = P(Y=1|x).
- Cross-entropy / negative log-likelihood losses are built from the PMF of the label.
- Discrete counts (word counts, clicks) are modelled by PMFs in Naive Bayes and language models.
### Quick recall
- Define PMF. → pₓ(xᵢ)=P(X=xᵢ), with 0≤p≤1 and Σp=1.
- PMF of Bernoulli(p)? → p at 1, 1−p at 0.
- How to get P(X∈A)? → Sum pₓ over values in A.
---

## Lec 36: Types of Discrete Random Variables and Their Probability Distributions
### Key ideas
- Binomial X ~ Bin(n,p): number of successes in n Bernoulli trials.
  P(X=k) = C(n,k) pᵏ (1−p)ⁿ⁻ᵏ, k=0,1,…,n (0 otherwise). C(n,k) counts the arrangements of k successes.
- Required conditions: two-outcome trials; finite n; same success probability p in every trial; trials independent. Together: i.i.d. Bernoulli trials.
- Sampling with replacement keeps p fixed (binomial); sampling without replacement (e.g. drawing red cards 26/52 → 25/51 → …) changes p and breaks independence, so binomial fails.
- Geometric X ~ Geom(p): trial number of the first success.
  P(X=k) = (1−p)ᵏ⁻¹ p, k=1,2,3,… (k−1 failures then a success). Stop at first success; countably infinite range.
- Same i.i.d. requirement. Past trials do not influence future ones.
- Binomial = finite trials, count successes; Geometric = run until first success.
- Equally likely / discrete uniform on n values: P(X=xᵢ)=1/n for each i (fair coin, fair die).
- Poisson X ~ Poisson(λ): number of arrivals in a fixed interval, λ = average arrival rate; P(X=k) = e^(−λ) λᵏ / k!, k=0,1,2,…
- Bernoulli ≡ Bin(1,p).
### Worked example
Probability of exactly 2 heads in 3 tosses (fair coin): C(3,2)(½)²(½)¹ = 3/8.
### ML connection
- i.i.d. assumption: training samples are assumed independent and identically distributed; the likelihood factorises as a product.
- Binomial/Bernoulli likelihood gives binary cross-entropy (logistic regression); categorical/uniform generalise to multi-class.
- Poisson regression models count data (arrivals, clicks, event counts); Poisson/multinomial appear in text models.
- Geometric models "number of attempts until first success", e.g. waiting time in sampling or bandit exploration.
### Quick recall
- Binomial PMF? → C(n,k)pᵏ(1−p)ⁿ⁻ᵏ.
- Geometric PMF? → (1−p)ᵏ⁻¹p for k=1,2,…
- Why does sampling without replacement break the binomial? → p changes and trials become dependent (not i.i.d.).
---

## Lec 37: Continuous Random Variables
### Key ideas
- Continuous RV: range is an interval (uncountably many values), so P(X = x₀) = 0 for any single point; PMF is useless.
- Use density (like mass per unit volume): PDF f_X(x), with P(a ≤ X ≤ b) = ∫ₐᵇ f_X(x) dx (area under curve).
- PDF properties: f_X(x) ≥ 0 (can exceed 1; it is not a probability) and ∫₋∞^∞ f_X(x) dx = 1.
- Important continuous distributions:
  | Name | PDF | Use |
  |---|---|---|
  | Uniform(a,b) | 1/(b−a), a<x≤b; 0 else | all sub-intervals equally likely |
  | Exponential(λ) | λe^(−λx), x≥0; 0 else | lifetime/waiting time |
  | Gaussian N(μ,σ²) | (1/(σ√(2π))) exp(−(x−μ)²/(2σ²)) | bell curve, symmetric about μ |
- Discrete PMF: spikes at range points; continuous PDF: defined everywhere on the interval.
- CDF: F_X(x) = P(X ≤ x). Exists for both discrete and continuous RVs (PMF/PDF exist only for the respective type).
  - P(a < X ≤ b) = F_X(b) − F_X(a)
  - Non-decreasing, right-continuous, F(−∞)=0, F(∞)=1
  - Discrete: step function; jump height at x = pₓ(x) = F(x⁺) − F(x⁻)
  - Continuous: f_X(x) = dF_X(x)/dx; no jumps ⇒ point mass 0.
- Open question: can we describe an RV without knowing PMF/PDF/CDF? (leads to moments/expectation).
### Worked example
Uniform on [1,2]: f(x)=1/(2−1)=1 on [1,2]; area = 1.
### ML connection
- Regression targets and noise are modelled as continuous RVs; Gaussian noise assumption ⇒ MSE loss (MLE of a Gaussian).
- Gaussian is used in initialisation, GMMs, Gaussian processes, VAEs, Bayesian priors/posteriors.
- Likelihood of continuous data uses the PDF value (density, not probability); log-likelihood sums log f(xᵢ).
- Exponential models waiting times/lifetimes (survival analysis); uniform used for random initialisation and sampling.
### Quick recall
- Why is P(X=x₀)=0 for continuous X? → Uncountably many points; probability only over intervals via ∫ of the PDF.
- Relation between PDF and CDF? → f = dF/dx; F(x)=∫₋∞ˣ f.
- Gaussian PDF? → (1/(σ√2π)) e^(−(x−μ)²/(2σ²)).
---

## Lec 38: Expected Value of Random Variable
### Key ideas
- PMF/PDF fully describe a RV; when unavailable, summarize with one typical number: the **expected value** (mean) μ = E[X].
- Discrete: E[X] = Σᵢ xᵢ p_X(xᵢ). Continuous: E[X] = ∫₋∞^∞ x f_X(x) dx. (Weighted average; may be infinite / not exist for some distributions.)
- Interpretations: long-run average over many trials; centre of mass of the PMF/PDF; "DC value" of a signal; best constant predictor under squared error.
- Standard means:

| Distribution | E[X] |
|---|---|
| Bernoulli(p) | p |
| Binomial(n,p) | np (sum of n i.i.d. Bernoullis) |
| Geometric(p) | 1/p (expected trials to first success) |
| Poisson(λ) | λ |
| Uniform(a,b) | (a+b)/2 |
| Exponential(λ) | 1/λ |
| Gaussian(μ,σ²) | μ |

- Properties: E[aX+b] = aE[X]+b (linearity). E[X] need not be a possible value (fair die: 3.5) and is not the mode; different PMFs can share the same mean.
- Vector view: with x = (x₁..xₙ)ᵀ and probability vector p, E[X] = xᵀp (dot product, Σpᵢ = 1ᵀp = 1). Plain average = xᵀ1 / (1ᵀ1): projection of the data onto the all-ones direction.
- **Mean is the best predictor**: MSE(b) = E[(X−b)²] = E[X²] − 2bE[X] + b². d/db: −2E[X] + 2b = 0 ⇒ b = E[X]; second derivative 2 > 0 ⇒ minimum.
- Mean alone hides spread (average salary 10 L could be 20+0 or 10+10) ⇒ need variance.
### Worked example
Die: E[X] = Σ k·(1/6) = 3.5. Deviations of {1,2,3} from mean 2 are {−1,0,1}, averaging 0, so use squared deviations.
### ML connection
- Expected loss (risk) = E[ℓ(y, ŷ)]; training minimizes the empirical average of losses.
- Mean-squared error: the minimizer of squared loss is the mean (regression predicts conditional mean).
- Mean of features/centering of data matrix before PCA; centroid in k-means.
- Expected value of Bernoulli/Poisson/Gaussian gives parameters of likelihood models.
### Quick recall
- E[Binomial(n,p)]? → np
- Which constant b minimizes E[(X−b)²]? → b = E[X]
- E[aX+b]? → aE[X]+b
- Mean of Geometric(p)? → 1/p
---

## Lec 39: Moments and Variance
### Key ideas
- Moment about a constant c: E[(X−c)ⁿ] = Σ (xᵢ−c)ⁿ p(xᵢ) or ∫ (x−c)ⁿ f(x) dx.
- c = 0: **raw moments** E[Xⁿ]; first raw moment = mean μ.
- c = μ: **central moments** E[(X−μ)ⁿ]; location-invariant. First central moment = 0.
- **Variance** = 2nd central moment: σ² = Var(X) = E[(X−μ)²] = E[X²] − (E[X])². Standard deviation σ = √Var(X). Measures spread about the mean (analogue of signal power).
- Squaring avoids cancellation of positive and negative deviations (E[X−μ] = 0 always).
- Derivation: E[X²−2μX+μ²] = E[X²] − 2μ² + μ² = E[X²] − μ².
- Properties: Var(X) ≥ 0; Var(b) = 0 for a constant; Var(aX+b) = a²Var(X) (shift does not change spread, scale squares it).
- Variance is NOT linear: Var(X+X) = Var(2X) = 4Var(X) ≠ Var(X)+Var(X). In general Var(g₁(X)+g₂(X)) ≠ Var(g₁)+Var(g₂).
- Standard variances:

| Distribution | Var |
|---|---|
| Bernoulli(p) | p(1−p) (E[X²]=p, minus p²) |
| Binomial(n,p) | np(1−p) (n independent Bernoullis) |
- Mean + variance give a rough picture of a RV; Gaussian is fully described by (μ, σ²). All moments together characterize a distribution (moment generating function, not covered).
### Worked example
Bernoulli: E[X²] = 0²(1−p)+1²p = p, so Var = p − p² = p(1−p).
### ML connection
- Feature standardization uses mean and std: z = (x−μ)/σ.
- Bias-variance tradeoff: error decomposes into bias² + variance + noise.
- Var(aX+b)=a²Var(X) governs how feature scaling affects covariance and gradient magnitudes.
- Gaussian noise models (zero mean, variance σ²) in regression and generative models.
### Quick recall
- Var(X) in terms of raw moments? → E[X²] − (E[X])²
- Var(aX+b)? → a²Var(X)
- Is Var(X+X) = 2Var(X)? → No, 4Var(X)
- Var of Binomial(n,p)? → np(1−p)
---

## Lec 40: Joint Distributions and Marginals
### Key ideas
- Study several RVs together: do they influence each other, in which direction, or are they independent? Pairs generalize to n-dim random vectors (features).
- **Joint PMF** (discrete): p_XY(xᵢ,yⱼ) = P(X=xᵢ, Y=yⱼ) (analogue of P(A∩B)). Properties: 0 ≤ p ≤ 1; Σᵢ Σⱼ p_XY(xᵢ,yⱼ) = 1. Represented as a table.
- **Marginals**: sum out the other variable: p_X(xᵢ) = Σⱼ p_XY(xᵢ,yⱼ); p_Y(yⱼ) = Σᵢ p_XY(xᵢ,yⱼ).
- **Joint PDF** (continuous): P(X,Y in region) = ∬ f_XY dx dy; ∬ f_XY = 1 (volume under surface = 1). Marginals: f_X(x) = ∫ f_XY(x,y) dy; f_Y(y) = ∫ f_XY(x,y) dx.
- **Independence**: p_XY(x,y) = p_X(x)p_Y(y) (or f_XY = f_X f_Y) for ALL (x,y); a single failure means dependent. Same as P(A∩B)=P(A)P(B).
- **Joint CDF**: F_XY(x,y) = P(X ≤ x, Y ≤ y). Properties: 0 ≤ F ≤ 1; F(x,∞) = F_X(x); F(∞,y) = F_Y(y); F(∞,∞) = 1; F(x,−∞) = F(−∞,y) = 0; non-decreasing in each argument.
- Rectangle probability: P(x₁<X≤x₂, y₁<Y≤y₂) = F(x₂,y₂) − F(x₂,y₁) − F(x₁,y₂) + F(x₁,y₁).
### Worked example
X (coin: 0/1) and Y (die: 1..6) give a 2×6 joint table; row sums give p_X, column sums give p_Y; independent if each cell = product of its marginals.
### ML connection
- Features X₁..X_d and label Y form a joint distribution p(x,y); classification asks about p(y|x).
- Marginalization (summing/integrating out variables) appears in latent-variable models, Bayesian inference and probabilistic graphical models.
- Naive Bayes assumes features are conditionally independent so the joint factorizes into a product.
- Joint CDFs/densities underlie generative modelling (density estimation).
### Quick recall
- How to get p_X from p_XY? → Sum over y
- Independence condition? → Joint = product of marginals at every point
- Total mass of a joint PMF? → 1
- F_XY(x,∞)? → F_X(x)
---

## Lec 41: Joint Moments of Random Variables
### Key ideas
- For Z = g(X,Y): E[g(X,Y)] = Σᵢ Σⱼ g(xᵢ,yⱼ) p_XY(xᵢ,yⱼ) (integral for continuous).
- **Sum**: E[X+Y] = E[X]+E[Y], so E[aX+bY] = aE[X]+bE[Y] (linearity; no independence needed).
- **Product**: E[XY] = ΣΣ xᵢyⱼ p_XY. If X, Y independent, E[g(X)h(Y)] = E[g(X)]E[h(Y)], so E[XY] = E[X]E[Y]. Converse is false.
- Joint raw moment E[XᵐYⁿ]; E[XY] is the **correlation**. If E[XY] = 0, X and Y are **orthogonal**.
- Joint central moment E[(X−μ_X)ᵐ(Y−μ_Y)ⁿ]; (1,0) and (0,1) are zero.
- **Covariance** = (1,1) central moment: Cov(X,Y) = E[(X−μ_X)(Y−μ_Y)] = E[XY] − E[X]E[Y].
- Cov = 0 ⇒ **uncorrelated**.
- Variance of a sum: Var(X+Y) = Var(X) + Var(Y) + 2Cov(X,Y).
- Independent ⇒ uncorrelated (Cov = 0) ⇒ Var(X+Y) = Var(X)+Var(Y): "Pythagoras of statistics" σ_Z² = σ_X² + σ_Y² (e.g. binomial variance = sum of Bernoulli variances).
- Uncorrelated does NOT imply independent (counterexample in next lecture).
### Worked example
Var(X+Y) = E[(X+Y)²] − (E[X]+E[Y])² = Var(X) + Var(Y) + 2(E[XY] − E[X]E[Y]).
### ML connection
- Covariance is the building block of the covariance matrix used in PCA, Gaussian models and LDA.
- Var(Σ wᵢXᵢ) = wᵀΣw: variance of a linear combination (PCA directions, portfolio-style/ensemble variance).
- Averaging n independent estimates divides variance by n (ensembles, bagging, SGD minibatches); correlation among them reduces this benefit.
- Orthogonality of zero-mean features corresponds to zero correlation, i.e. decorrelated features.
### Quick recall
- E[X+Y]? → E[X]+E[Y] always
- Cov(X,Y) formula? → E[XY] − E[X]E[Y]
- Var(X+Y)? → Var X + Var Y + 2Cov(X,Y)
- Independent ⇒ uncorrelated; converse? → Not true in general
---

## Lec 42: Independence and Correlation
### Key ideas
- Cov(X,Y) = 0 ⇔ E[XY] = E[X]E[Y]. Tempting but wrong to conclude p_XY = p_X p_Y, i.e. independence.
- **Counterexample** (one is enough to disprove): four equiprobable points (0,1), (0,−1), (1,0), (−1,0), each with probability 1/4.
  - Marginals: p_X(−1,0,1) = (1/4, 1/2, 1/4); same for Y. E[X] = E[Y] = 0.
  - E[XY] = 0 because every point has x=0 or y=0. So Cov = 0 (uncorrelated).
  - Not independent: p_XY(−1,−1) = 0 ≠ p_X(−1)p_Y(−1) = 1/16; also knowing Y=±1 forces X=0, and X=±1 forces Y=0.
- Covariance captures only **linear** dependence; nonlinear relations (here |X|+|Y| = 1) give zero covariance.
- Problem: covariance depends on units (kg·cm vs lb·in; ₹² vs $²), so scaling data by 80 each rescales it by 6400.
- Fix: standardize each variable by its standard deviation (a "length" measure, like normalizing a vector to unit length).
- **Correlation coefficient** ρ_XY = E[((X−μ_X)/σ_X)((Y−μ_Y)/σ_Y)] = Cov(X,Y)/(σ_Xσ_Y), dimensionless.
### Worked example
Four-point example: E[X]=E[Y]=0, E[XY]=0 ⇒ Cov=0, yet X and Y are strongly dependent.
### ML connection
- Correlation (not covariance) is used to compare features on different scales; same motivation as feature standardization.
- Zero correlation between features does not mean the features are independent: nonlinear dependencies can be missed (motivates mutual information, kernels, nonlinear models).
- Correlation matrices guide feature selection and detection of multicollinearity in regression.
### Quick recall
- Cov=0 ⇒ independent? → No; only no linear relationship
- Definition of ρ_XY? → Cov(X,Y)/(σ_Xσ_Y)
- Why divide by σ_X σ_Y? → Remove units/scale
- Which relations does covariance miss? → Nonlinear ones
---

## Lec 43: Correlation and Covariance
### Key ideas
- ρ_XY = Cov(X,Y)/(σ_Xσ_Y) is the covariance of standardized variables (z-scores have mean 0, variance 1).
- Range: −1 ≤ ρ_XY ≤ 1 (Cauchy-Schwarz). Analogy: cos θ = u·v/(‖u‖‖v‖) ⇒ ρ is the cosine similarity of centred variables.
- ρ = +1: perfectly positively (linearly) correlated: X up ⇒ Y up. ρ = −1: perfectly negatively correlated: X up ⇒ Y down. ρ = 0: uncorrelated (no linear relation; may still have a nonlinear one).
- Independent ⇒ uncorrelated; uncorrelated ⇏ independent.
- **Bivariate Gaussian**: f_XY(x,y) = 1/(2πσ_Xσ_Y√(1−ρ²)) · exp{ −1/(2(1−ρ²)) [ ((x−μ_X)/σ_X)² − 2ρ((x−μ_X)/σ_X)((y−μ_Y)/σ_Y) + ((y−μ_Y)/σ_Y)² ] }.
- Special case ρ = 0: the cross term and √(1−ρ²) vanish, so f_XY = f_X(x)·f_Y(y), a product of marginals. **Uncorrelated jointly Gaussian variables are independent** (the one family where converse holds).
- Surface of the bivariate Gaussian is a "cowboy hat" (bell in 3D); contours are ellipses.
- **Correlation does not imply causation.**
- Orthogonal: E[XY] = 0; uncorrelated: Cov = 0 (same for zero-mean variables).
### Worked example
Classes bunked vs attendance %: ρ near −1. Classes attended vs attendance %: ρ near +1.
### ML connection
- Correlation matrix / covariance matrix of features underlie PCA, Mahalanobis distance and multivariate Gaussian models.
- Decorrelating jointly Gaussian features (PCA/whitening) makes them independent.
- Cosine similarity and Pearson correlation are the same geometric idea (angle between centred vectors).
- Correlated features hurt linear regression conditioning; correlation findings never prove causal effects.
### Quick recall
- Range of ρ? → [−1, 1]
- Gaussian with ρ=0 ⇒? → Independent (joint pdf factorizes)
- ρ geometric analogue? → cos θ between centred vectors
- Does correlation imply causation? → No
---

## Lec 44: Joint Moments of Continuous Random Variables and Conditioning of Random Variables
### Key ideas
- Continuous joint moments: replace sums by integrals. E[XᵐYⁿ] = ∬ xᵐ yⁿ f_XY(x,y) dy dx.
  - (m,n)=(1,0) → E[X]; (0,1) → E[Y]; (1,1) → E[XY] (correlation).
  - Cov(X,Y) = E[(X−μ_X)(Y−μ_Y)] = ∬ (x−μ_X)(y−μ_Y) f_XY dy dx; correlation coefficient etc. carry over unchanged.
- Joint PMF/PDF = probability of an intersection of events: p_XY(xᵢ,yⱼ) = P(X=xᵢ ∩ Y=yⱼ).
- Conditional probability: P(A|B) = P(A∩B)/P(B) = updated probability of A after learning B. If A, B independent, no update.
- Conditional PMF: p_{Y|X}(yⱼ|xᵢ) = p_XY(xᵢ,yⱼ) / p_X(xᵢ).
  - It is a valid PMF in y for each fixed x: 0 ≤ p ≤ 1 and Σⱼ p_{Y|X}(yⱼ|xᵢ) = 1. So it is a family of PMFs, one per x.
  - Summing over the conditioning variable (Σᵢ p_{Y|X}(yⱼ|xᵢ)) need NOT equal 1.
- Conditional PDF: f_{Y|X}(y|x) = f_XY(x,y)/f_X(x), where f_X(x) = ∫ f_XY(x,y) dy. Likewise f_{X|Y}(x|y) = f_XY(x,y)/f_Y(y), f_Y(y) = ∫ f_XY dx.
- Law of total probability: p_Y(y) = Σᵢ p_{Y|X}(y|xᵢ) p_X(xᵢ); joint = conditional × marginal.
- Bayes' theorem for RVs:
  - Discrete: p_{Y|X}(yⱼ|xᵢ) = p_{X|Y}(xᵢ|yⱼ) p_Y(yⱼ) / Σⱼ p_{X|Y}(xᵢ|yⱼ) p_Y(yⱼ)
  - Continuous: f_{Y|X}(y|x) = f_{X|Y}(x|y) f_Y(y) / ∫ f_{X|Y}(x|y) f_Y(y) dy
### Worked example
Pick one of two coins (fair / two-headed) at random, toss 5 times; P(≥ k heads) = Σ P(K=k | coin)·P(coin). Given the coin, #heads is Binomial(5, p) with p depending on the coin; the answer mixes the conditional PMFs via total probability.
### ML connection
- Classification is conditioning: given features x, find P(class | x); Bayes' theorem combines likelihood p(x|class) and prior p(class) into a posterior.
- Posterior f(y|x) = f(x|y) f(y) / ∫ f(x|y) f(y) dy is the core of Bayesian classifiers and Bayesian inference (the denominator is the evidence).
- Mixture models (choose a component, then sample) use exactly this "marginalise over a hidden choice" structure.
- Covariance/correlation of continuous features come from the same joint-moment integrals.
### Quick recall
- Q: Conditional PDF f_{Y|X}(y|x)? → f_XY(x,y)/f_X(x).
- Q: What does Σⱼ p_{Y|X}(yⱼ|xᵢ) equal for fixed xᵢ? → 1.
- Q: Continuous analogue of a sum in joint moments? → Double integral against the joint PDF.
---

## Lec 45: Markov Inequality
### Key ideas
- CDF: F_X(k) = P(X ≤ k), always defined. Tail probability: P(X ≥ k) = 1 − P(X < k) tends to 0 as k → ∞.
- Goal: bound the tail probability using little information (no distribution given).
- Markov inequality: for a non-negative random variable X with finite mean and k > 0,
  - P(X ≥ k) ≤ E[X]/k
  - Distribution-free; fails for variables taking negative values.
- Intuition (class heights): total height = N·mean ≥ (number with height ≥ k)·k, so fraction ≥ k is at most mean/k.
- Bound quality: can be loose, tight, or useless.

| Case | E[X] | Markov bound | Actual |
|---|---|---|---|
| Binomial(10, 1/5), P(X ≥ 8) | 2 | 0.25 | ≈ 0.0079 (very loose) |
| P(X=5)=1/25, P(X=0)=24/25, P(X ≥ 5) | 1/5 | 1/25 | 1/25 (exact, tight) |
| Fair die, P(X ≥ 3) | 3.5 | 3.5/3 ≈ 1.17 | 2/3 (bound > 1, useless) |

- Markov uses only the mean; a tighter bound needs another parameter (variance), which leads to Chebyshev.
### Worked example
- Mean height 160 cm: P(height ≥ 180) ≤ 160/180 ≈ 0.89.
### ML connection
- Basis for concentration inequalities (Chebyshev, Chernoff, Hoeffding) used in generalisation bounds and PAC learning.
- Bounding the probability of large losses/errors, with only the expected loss known.
- Applied to non-negative quantities such as losses, runtimes, counts, or squared errors (Markov on (X−μ)² gives Chebyshev).
### Quick recall
- Markov statement? → For X ≥ 0, P(X ≥ k) ≤ E[X]/k.
- Requirement on X? → Non-negative with finite mean; no distribution needed.
- Why is it weak? → It uses only the mean; bounds can exceed 1 or be far above the true tail.
---

## Lec 46: Chebychev Inequality
### Key ideas
- Markov (recap): X ≥ 0, k>0: P(X ≥ k) ≤ E[X]/k. Can be loose (even bound > 1) and needs X non-negative.
- Chebyshev: for any real-valued X with mean μ, variance σ², any k>0:
  P(|X−μ| ≥ k) ≤ σ²/k².
  - Derivation: |X−μ| ≥ k ⇔ (X−μ)² ≥ k²; (X−μ)² ≥ 0, so apply Markov: P((X−μ)² ≥ k²) ≤ E[(X−μ)²]/k² = σ²/k².
- In standard-deviation units (k = nσ): P(|X−μ| ≥ nσ) ≤ 1/n². Tail mass beyond n std devs shrinks at least like 1/n².
- Both Markov and Chebyshev are distribution-free: only mean (and variance) are needed, not the distribution; bounds are generally conservative.
- Example: mean 4, variance 2: P(|X−4| ≥ 2) ≤ 2/4 = 1/2.
- Population vs sample: population = whole set; sample = subset (random samples, "large" n ≳ 30).
- Sample mean is itself a random variable.
  - Population {1,2,3,4,5}, mean 3. All size-2 samples (10 of them) have means averaging to 3; all size-3 samples also average to 3.
  - So E[sample mean] = population mean.
- Setup: X₁,…,Xₙ i.i.d. copies of X; sample mean Mₙ = (X₁+…+Xₙ)/n.
  - E[Mₙ] = E[X], Var(Mₙ) = Var(X)/n.
  - Mₙ → E[X] in probability as n→∞ (law of averages).
### Worked example
Chebyshev with μ=4, σ²=2, k=2 gives P(|X−4| ≥ 2) ≤ 1/2 regardless of distribution. For n=3, the 10 size-3 sample means (2, 7/3, 8/3, …, 4) average to 3.
### ML connection
- Chebyshev gives distribution-free guarantees: how far an estimate (e.g. empirical mean of loss/gradient) can stray from its expectation.
- Var(Mₙ)=σ²/n justifies averaging over mini-batches/more data to reduce noise; error ~ σ/√n.
- Underlies generalization/concentration arguments (empirical risk → expected risk as n grows).
- Treating the sample mean as a random variable is the basis for estimators and confidence intervals.
### Quick recall
- Q: Chebyshev inequality? → P(|X−μ| ≥ k) ≤ σ²/k².
- Q: Bound for deviation beyond nσ? → ≤ 1/n².
- Q: E[Mₙ] and Var(Mₙ)? → E[X] and Var(X)/n.
---

## Lec 47: Central Limit Theorem
### Key ideas
- Recap: Markov and Chebyshev bound tail probabilities using only mean/variance, independent of the distribution (Chebyshev: P(|X−μ|≥nσ) ≤ 1/n²).
- Sampling distribution = distribution of the sample mean X̄ over repeated samples of the same size n; its mean equals the population mean.
- Dice illustration: single fair die is uniform on 1..6 (pmf 1/6 each), mean 3.5.
  - Sum of 2 dice: values 2..12 with counts 1,2,3,4,5,6,5,4,3,2,1 (out of 36) — triangular, still centred at 7 (mean of average 3.5).
  - Average of 2 dice: values 1, 1.5, …, 6, still centred at 3.5.
  - More dice (n=3,4,…) → shape becomes bell-like (normal), centre stays at 3.5.
- Central Limit Theorem: random samples of n observations from ANY population (any shape) with finite mean μ and std dev σ ⇒ for large n,
  X̄ ≈ Normal(μ, σ²/n), i.e. standard deviation σ/√n (standard error).
  - Approximation improves as n grows.
- Spread of X̄ (σ/√n) is much smaller than spread of the population σ; the error between sample mean and μ shrinks with n.
- The population need not be normal; CLT is what makes the normal distribution ubiquitous.
- Next idea: can a sample be treated geometrically as a vector? (leads to sample geometry).
### Worked example
Die roll: μ = (1+…+6)/6 = 3.5. Averaging n rolls gives X̄ ~ approx N(3.5, σ²/n), σ² = 35/12, so the distribution of X̄ narrows around 3.5 as n increases.
### ML connection
- Justifies Gaussian approximations of averaged quantities: mini-batch gradients, empirical loss, estimators.
- Standard error σ/√n explains why more data/larger batches reduce noise only as 1/√n (diminishing returns).
- Basis for confidence intervals, hypothesis tests and A/B testing of model performance.
- Motivates Gaussian noise assumptions in regression and why Gaussians appear in many ML models.
### Quick recall
- Q: CLT statement? → Mean of n i.i.d. samples ≈ N(μ, σ²/n) for large n, whatever the population shape.
- Q: Standard deviation of the sample mean? → σ/√n.
- Q: What does the sampling distribution center on? → The population mean μ.
---

## Lec 48: Sample Geometry
### Key ideas
- Data matrix X is n×p: n rows = n observations (samples), p columns = p variables. Each row is one multivariate observation; each column is n measurements of one variable.
- Two views: n points in p-dimensional space (rows), or p vectors in n-dimensional space (columns). Sample geometry uses the second.
- Mean as center of gravity: x̄ = (1/n)Σ xⱼ (the balance point of the scatter of points).
- Sample mean as projection: for column xᵢ ∈ ℝⁿ and 1 = (1,…,1)ᵀ,
  x̄ᵢ = (1ᵀxᵢ)/(1ᵀ1) = (1/n)1ᵀxᵢ ⇒ projection of xᵢ onto 1 is x̄ᵢ·1; its length is √n·|x̄ᵢ|.
- Deviation vector: dᵢ = xᵢ − x̄ᵢ·1.
  - dᵢ ⟂ x̄ᵢ·1 (mean part and deviation part are orthogonal: Pythagorean split of xᵢ).
  - ‖dᵢ‖² = Σⱼ (xⱼᵢ − x̄ᵢ)² = n·sᵢᵢ (n × variance) ⇒ length of dᵢ ∝ standard deviation.
- Covariance from dot product: dᵢ·dₖ = Σⱼ (xⱼᵢ − x̄ᵢ)(xⱼₖ − x̄ₖ) = n·sᵢₖ.
- Correlation as cosine: rᵢₖ = sᵢₖ/√(sᵢᵢ sₖₖ) = dᵢ·dₖ/(‖dᵢ‖‖dₖ‖) = cos θᵢₖ.
  - r ≈ +1: deviation vectors point same way; −1: opposite; 0: orthogonal.
  - Explains why correlation lies in [−1,1] (Cauchy–Schwarz).
| Statistic | Vector-space meaning |
|---|---|
| mean x̄ᵢ | projection of xᵢ onto 1 |
| std dev | ‖dᵢ‖/√n |
| covariance sᵢₖ | dᵢ·dₖ / n |
| correlation | cos θ between dᵢ, dₖ |
### Worked example
X = [[4,2],[1,4],[4,6]]: x̄₁=3, x̄₂=4. d₁ = (1,−2,1), d₂ = (−2,0,2). ‖d₁‖² = 6, d₁·d₂ = 0 ⇒ uncorrelated (orthogonal deviation vectors).
### ML connection
- The n×p data matrix (samples × features) is the standard ML input; centering = subtracting the projection onto 1.
- Covariance matrix = (1/n) DᵀD for centered data D; basis of PCA, whitening and Gaussian models.
- Correlation as cosine similarity of centered features links statistics to inner products used in kernels and feature selection.
- Orthogonal/decorrelated features correspond to orthogonal deviation vectors.
### Quick recall
- Q: Sample mean geometrically? → Projection of the data vector onto the all-ones vector.
- Q: ‖dᵢ‖² equals? → n × sample variance.
- Q: Sample correlation equals? → cos of angle between deviation vectors.
---

## Lec 49: Covariance Matrix & its properties
### Key ideas
- Random vector X = (X₁,…,Xₙ)ᵀ; E[X] = (E[X₁],…,E[Xₙ])ᵀ. Linearity: E[aᵀX] = aᵀE[X].
- Var(ΣXᵢ) = Σᵢ Σⱼ Cov(Xᵢ, Xⱼ). For two variables: Var(X₁+X₂) = Var X₁ + 2Cov(X₁,X₂) + Var X₂ = 1ᵀC_X 1.
- Covariance matrix: C_X = E[(X − E X)(X − E X)ᵀ]; diagonal = variances, off-diagonal = covariances (entry ij = Cov(Xᵢ,Xⱼ)).
- Var(aᵀX) = aᵀC_X a.
- Properties:
  1. Symmetric: C_Xᵀ = C_X (Cov(Xᵢ,Xⱼ) = Cov(Xⱼ,Xᵢ)); real symmetric, so orthogonally diagonalizable with real eigenvalues.
  2. Positive semidefinite: aᵀC_X a = Var(aᵀX) ≥ 0 ∀ a ⇒ all eigenvalues ≥ 0. (Positive definite: all λ > 0; negative: all < 0; indefinite: mixed signs.)
  3. Uncorrelated variables ⇒ off-diagonals 0 ⇒ C_X diagonal (independent ⇒ uncorrelated, not conversely).
  4. Linear transform Y = AX: C_Y = A C_X Aᵀ.
  5. Always diagonalizable: V⁻¹C_X V = Λ (V = modal matrix of eigenvectors, invertible; orthogonal/orthonormal V for a symmetric matrix). Choosing A = Vᵀ gives decorrelated variables with variances λᵢ.
### ML connection
- PCA: eigendecomposition of the covariance matrix gives decorrelated principal components; λᵢ = variance along the i-th direction.
- Whitening/decorrelation: Y = Λ^(−1/2)VᵀX has identity covariance; also used for feature scaling.
- Multivariate Gaussian N(μ, Σ): Σ is a PSD covariance matrix; Mahalanobis distance uses Σ⁻¹ (LDA/QDA, Gaussian mixtures).
- C_Y = A C Aᵀ governs how uncertainty propagates through linear layers/Kalman filters; the PSD property is what makes covariance valid (kernel matrices are also PSD).
### Quick recall
- Covariance matrix definition? → E[(X−μ)(X−μ)ᵀ], symmetric with variances on the diagonal.
- Why PSD? → aᵀCa = Var(aᵀX) ≥ 0, so all eigenvalues ≥ 0.
- Covariance of Y = AX? → A C_X Aᵀ.
---

## Lec 50: Functions, Derivatives, Infinite Series
### Key ideas
- ML = optimizing an objective function over model parameters (variables that control how well the model explains data). Calculus supplies the tools (derivatives, gradients, Jacobian, Hessian, chain rule).
- Least squares recap: when b ∉ col(A), minimize ‖b − Ax‖² over x (linear regression: fit slope/intercept to minimize squared error).
- Function: rule mapping each input in the domain to a unique output in the codomain (range = actual outputs). Here f: ℝ → ℝ.
- Derivative = instantaneous rate of change (sensitivity of output to small input change):
  f′(x) = df/dx = lim_{h→0} [f(x+h) − f(x)]/h (provided the limit exists; no jumps/discontinuities).
- Standard derivatives: (xⁿ)′ = n xⁿ⁻¹, (sin x)′ = cos x, (cos x)′ = −sin x, (eˣ)′ = eˣ.
- Higher derivatives: f′ = slope (increasing/decreasing); f″ = rate of change of slope (curvature; acceleration); f‴ = jerk; fⁿ = dⁿf/dxⁿ.
- Power series: if f(x) = a₀ + a₁x + a₂x² + …, then f(0)=a₀, f′(0)=a₁, f″(0)=2a₂, f‴(0)=6a₃ ⇒ aₙ = f⁽ⁿ⁾(0)/n!.
- Maclaurin series: f(x) = f(0) + f′(0)x + f″(0)x²/2! + f‴(0)x³/3! + …
- Taylor series about x₀: f(x) = Σ f⁽ⁿ⁾(x₀)(x−x₀)ⁿ / n! (if it converges). It is an infinite basis expansion in powers (x−x₀)ⁿ, like Fourier series with sines/cosines.
- Truncating gives linear, quadratic, … approximations.
### Worked example
f(x)=eˣ: all derivatives at 0 equal 1, so aₙ = 1/n! and eˣ = 1 + x + x²/2! + x³/3! + …
### ML connection
- Training = minimizing a loss w.r.t. parameters; first derivative zero gives candidate optima, second derivative distinguishes min/max.
- First-order Taylor approximation yields gradient descent; second-order yields Newton's method (Hessian).
- Chain rule (coming next) underlies backpropagation in neural networks.
- Least-squares/linear regression is the canonical example of an objective optimized via derivatives.
### Quick recall
- Q: Definition of f′(x)? → lim_{h→0}[f(x+h)−f(x)]/h.
- Q: Maclaurin coefficient aₙ? → f⁽ⁿ⁾(0)/n!.
- Q: Series for eˣ? → Σ xⁿ/n!.
---

## Lec 51: Differentiation Rules
### Key ideas
- Taylor series of f at x₀: f(x) = f(x₀) + Σₖ₌₁^∞ f⁽ᵏ⁾(x₀)(x−x₀)ᵏ/k!  (Maclaurin if x₀ = 0).
- Euler's formula from Taylor series: eⁱˣ = (1 − x²/2! + x⁴/4! − …) + i(x − x³/3! + x⁵/5! − …) = cos x + i sin x (using i² = −1).
- Differentiation rules (f, g differentiable):

| Rule | Formula |
|---|---|
| Sum | (f+g)′ = f′ + g′ |
| Product | (fg)′ = f′g + fg′  (NOT f′g′) |
| Quotient | (f/g)′ = (f′g − fg′)/g² |
| Chain | (f∘g)′(x) = f′(g(x))·g′(x), i.e. dz/dx = (dz/dy)(dy/dx) |

- Sum rule ⇒ d/dx is a linear operator: D(αf + βg) = αDf + βDg.
- Product rule derived by adding/subtracting f(x+Δx)g(x) in the limit numerator.
- Composition f∘g = f(g(x)) is not commutative: cos(x²) ≠ cos²x.
- Chain rule extends to longer chains: z = f(y), y = g(u), u = h(x) ⇒ dz/dx = (dz/dy)(dy/du)(du/dx).
### Worked example
z = sin√(x+1): y = √u, u = x+1 ⇒ dz/dx = cos(y) · 1/(2√u) · 1 = cos(√(x+1)) / (2√(x+1)).
### ML connection
- Chain rule is the core of backpropagation: a network is a composition of layer functions, and gradients are products of local derivatives.
- Linearity of differentiation lets loss gradients be computed term by term (sum of per-sample losses → sum of per-sample gradients).
- Taylor expansion underlies gradient descent (first-order) and Newton's method (second-order) approximations of a loss.
- eⁱˣ = cos x + i sin x underlies Fourier features and positional encodings.
### Quick recall
- Is (fg)′ = f′g′? → No; (fg)′ = f′g + fg′.
- Chain rule for z = f(g(x))? → f′(g(x))·g′(x).
- Why is differentiation linear? → (αf+βg)′ = αf′ + βg′.
- Maclaurin series of eˣ? → Σ xᵏ/k!
---

## Lec 52: Multivariate functions
### Key ideas
- Single-variable f: ℝ → ℝ, y = f(x) is a curve in the xy-plane. Two-variable f: ℝ² → ℝ, z = f(x,y) is a surface in 3D.
- Level curve: set {(x,y) : f(x,y) = c}; contour = collection of level curves (intersection of the graph with horizontal planes z = c).
  - f = √(x²+y²) (cone): level curves are concentric circles of radius c (a point at c = 0).
  - f = x + 2y (plane): level curves x + 2y = c are parallel lines.
- A multivariate function changes along each input direction, so one derivative is not enough → partial derivatives: vary one variable, hold the others fixed.
  - ∂f/∂x = lim_{h→0} [f(x+h, y) − f(x,y)]/h  (also written fₓ)
  - ∂f/∂y = lim_{h→0} [f(x, y+h) − f(x,y)]/h  (also written f_y)
### Worked example
- f = x² + y² (squared norm) ⇒ f_x = 2x, f_y = 2y.
- f = x₁x₂² + x₁³x₂ ⇒ ∂f/∂x₁ = x₂² + 3x₁²x₂, ∂f/∂x₂ = 2x₁x₂ + x₁³.
- f = √(x²+y²): with u = x²+y², f_x = x/√(x²+y²), f_y = y/√(x²+y²) (chain rule).
### ML connection
- A loss function L(w₁,…,w_n) is a map ℝⁿ → ℝ; its partial derivatives give each parameter's influence on the loss.
- Level curves/contour plots of the loss are the standard way to visualise optimisation paths.
- Squared norm ‖x‖² is the basis of L2 regularisation and squared-error loss; its partials are 2xᵢ.
### Quick recall
- Map type of z = f(x,y)? → ℝ² → ℝ (surface in 3D).
- Level curves of a cone √(x²+y²)? → Concentric circles.
- How is ∂f/∂x computed? → Differentiate w.r.t. x treating y as constant.
- ∂/∂xᵢ of ‖x‖²? → 2xᵢ.
---

## Lec 53: Gradient and Directional Derivatives
### Key ideas
- Gradient of f: ℝⁿ → ℝ (numerator layout): ∇f = [∂f/∂x₁ ∂f/∂x₂ … ∂f/∂xₙ], a 1×n row vector of partial derivatives (x itself stays a column vector).
- Directional derivative at point p in unit direction u:
  D_u f(p) = lim_{h→0} [f(p + hu) − f(p)]/h.
  - Define g(h) = f(x₀+hu₁, y₀+hu₂); then D_u f = g′(0).
  - Chain rule: g′(0) = fₓu₁ + f_y u₂ = ∇f · u.
- u must be a unit vector; normalise first: u = v/‖v‖.
- D_u f = ‖∇f‖ ‖u‖ cos θ = ‖∇f‖ cos θ, θ = angle between ∇f and u.

| θ | cos θ | D_u f | Meaning |
|---|---|---|---|
| 0° | 1 | +‖∇f‖ | steepest ascent (along ∇f) |
| 90° | 0 | 0 | along the level curve |
| 180° | −1 | −‖∇f‖ | steepest descent (along −∇f) |

- Hence ∇f ⟂ level curves; ‖∇f‖ measures steepness.
### Worked example
f = xy at (1,2), direction v = (3,4): ∇f = (y, x) = (2,1); u = (3/5, 4/5); D_u f = 2·3/5 + 1·4/5 = 2.
### ML connection
- Gradient descent moves along −∇L(θ) because it is the direction of steepest decrease of the loss: θ ← θ − η∇L.
- ‖∇f‖ → 0 signals a critical point, the usual stopping criterion in training.
- Directional derivatives describe loss slope along any parameter-space direction (e.g. line searches, loss-landscape slices).
### Quick recall
- Formula for D_u f? → ∇f · u (u unit).
- Direction of steepest ascent? → ∇f; descent is −∇f.
- Angle between ∇f and a level curve? → 90°.
- Max value of D_u f? → ‖∇f‖.
---

## Lec 54: Rules of partial derivatives, Jacobian, Hessian
### Key ideas
- Partial derivatives obey sum and product rules: ∂(f+g)/∂x = ∂f/∂x + ∂g/∂x; ∂(fg)/∂x = (∂f/∂x)g + f(∂g/∂x).
- Chain rule: if f(x₁,x₂) and xᵢ = xᵢ(t): df/dt = (∂f/∂x₁)(dx₁/dt) + (∂f/∂x₂)(dx₂/dt) = ∇f · (dx/dt).
- If xᵢ = gᵢ(s,t): [∂f/∂s ∂f/∂t] = ∇f · [[∂x₁/∂s, ∂x₁/∂t],[∂x₂/∂s, ∂x₂/∂t]] — the chain rule is a matrix product.
- Jacobian: for f: ℝⁿ → ℝᵐ, stack the gradients of f₁,…,f_m as rows ⇒ J ∈ ℝ^{m×n}, J_ij = ∂fᵢ/∂xⱼ.
  - Linear map f(x) = Ax has J = A.
- Layouts: numerator layout (gradients as rows, m×n) vs denominator layout (gradients as columns, n×m). Pick one and stay consistent.
- Hessian of f: ℝⁿ → ℝ: H_ij = ∂²f/∂xᵢ∂xⱼ (n×n). For continuous second partials, ∂²f/∂xᵢ∂xⱼ = ∂²f/∂xⱼ∂xᵢ ⇒ H is symmetric (real eigenvalues, orthogonal eigenvectors).
  - Row i of H = gradient of ∂f/∂xᵢ; a function of 2 variables has 4 second partials.
### Worked example
- f = (x₁x₂, x₃²): J = [[x₂, x₁, 0],[0, 0, 2x₃]] (2×3).
- f = ‖x‖² = x₁²+x₂²+x₃²: ∇f = 2xᵀ, H = 2I.
### ML connection
- Backprop = repeated chain rule; the Jacobian of each layer multiplies along the network.
- Jacobians describe how outputs of a vector-valued layer/model depend on inputs or parameters.
- The Hessian of the loss gives curvature: used in Newton's method and to test minima (positive definite).
- Hessian of squared loss/norm is constant (2I), so the loss is convex.
### Quick recall
- Shape of Jacobian for f: ℝⁿ → ℝᵐ (numerator layout)? → m×n.
- Why is the Hessian symmetric? → Mixed partials are equal for continuous second derivatives.
- Chain rule for f(x₁(t), x₂(t))? → ∇f · dx/dt.
- Hessian of ‖x‖²? → 2I.
---

## Lec 55: Matrix derivatives
> Written from the lecture's title and chapter list (no transcript available) using standard results; compare with the video if a detail differs.
### Key ideas
- **Convention:** for f: ℝⁿ → ℝ, the gradient ∇ₓf = ∂f/∂x is an n×1 **column** vector with entries ∂f/∂xᵢ. (Same convention as Lec 59.)
- **Basics:** derivatives are taken entry-wise and the result keeps the shape of x. For vector-valued f: ℝⁿ → ℝᵐ the derivative is the m×n **Jacobian** J with Jᵢⱼ = ∂fᵢ/∂xⱼ.
- **Linear form:** ∂(aᵀx)/∂x = a  (also ∂(xᵀa)/∂x = a).
- **Norm:** ‖x‖² = xᵀx → ∂(xᵀx)/∂x = 2x. For ‖x‖ = √(xᵀx): ∂‖x‖/∂x = x/‖x‖ (x ≠ 0).
- **Bilinear form** xᵀAy (A is m×n, x ∈ ℝᵐ, y ∈ ℝⁿ):
  - ∂(xᵀAy)/∂x = Ay
  - ∂(xᵀAy)/∂y = Aᵀx
  - ∂(xᵀAy)/∂A = xyᵀ
- **Quadratic form** xᵀAx:
  - ∂(xᵀAx)/∂x = (A + Aᵀ)x
  - A symmetric → 2Ax. Second derivative (Hessian) = A + Aᵀ (= 2A if symmetric).
- **Linear map:** ∂(Ax)/∂x = A (Jacobian).
- **Summary table** (gradient w.r.t. x, column convention):

| f(x) | ∇ₓf |
|---|---|
| aᵀx | a |
| xᵀx | 2x |
| ‖x‖ | x/‖x‖ |
| xᵀAy | Ay |
| xᵀAx | (A + Aᵀ)x; 2Ax if A = Aᵀ |
| ‖Ax − b‖² | 2Aᵀ(Ax − b) |

### Worked example
- f(x) = ‖Ax − b‖² = xᵀAᵀAx − 2bᵀAx + bᵀb. Using the rules (AᵀA is symmetric): ∇f = 2AᵀAx − 2Aᵀb = 2Aᵀ(Ax − b). Setting ∇f = 0 gives the normal equations AᵀAx = Aᵀb.
### ML connection
- Linear regression: the loss ‖Xw − y‖² has gradient 2Xᵀ(Xw − y); setting it to zero gives the closed form w = (XᵀX)⁻¹Xᵀy, and the same gradient drives gradient descent.
- Neural nets: backpropagation applies these Jacobian and gradient rules layer by layer through the chain rule.
- Regularisation: ridge's λ‖w‖² adds 2λw to the gradient (weight decay).
- PCA/covariance: the quadratic form wᵀΣw with its gradient 2Σw is what the Lagrangian in Lec 59 differentiates.
### Quick recall
- Q: ∂(aᵀx)/∂x? → a.
- Q: ∂(xᵀAx)/∂x for general A? → (A + Aᵀ)x; for symmetric A it is 2Ax.
- Q: ∂(xᵀAy)/∂y? → Aᵀx.
- Q: Gradient of ‖Ax − b‖²? → 2Aᵀ(Ax − b).

---

## Lec 56: Optimization Overview
### Key ideas
- Optimization = find the best solution to a problem: maximize or minimize an **objective function** (cost/loss in ML) by adjusting **decision variables**, possibly subject to **constraints** (restrictions on the decision variables).
- Unconstrained: min/max f(x) with no restriction on x. Constrained: optimize f subject to g(x) = c (or inequalities).
- Single-variable test (f continuous, differentiable):
  1. Solve f′(x) = 0 → critical points x*.
  2. Check f″(x*): > 0 → local minimum; < 0 → local maximum; = 0 → inconclusive (test sign change of f′).
- f″ is the "rate of change of the slope": positive means slope increasing (curve bends upward, valley); negative means peak.
- Examples of f″ = 0 at x* = 0: f = x³ → neither max nor min (inflection); f = x⁴ → minimum (f′ changes − to +).
- Multivariable analogue: gradient = 0 for critical point, Hessian replaces f″ (covered later).
- Constrained example: maximize f(x,y) = xy s.t. x + y = 100. Substitute y = 100 − x → maximize 100x − x²; f′ = 100 − 2x = 0 → x = 50; f″ = −2 < 0 → max. So x = y = 50, f = 2500.
- Substitution reduces a constrained problem to an unconstrained one; Lagrange multipliers generalize this (next lectures).
### Worked example
f(x) = x³ + (11/2)x² + 6x + 3. f′ = 3x² + 11x + 6 = (3x+2)(x+3) = 0 → x = −2/3, −3. f″ = 6x + 11: at −2/3 is +7 → local min, f = 31/27; at −3 is −7 → local max, f = 7.5.
### ML connection
- Training a model = minimizing a cost function over parameters (decision variables) θ.
- Most ML losses are multivariable, so gradient/Hessian generalize f′/f″.
- Constraints appear in ML as normalization (‖w‖ = 1 in PCA), regularization budgets, SVM margins.
### Quick recall
- Q: Second-derivative test at critical point x*? → f″(x*) > 0 min, < 0 max, = 0 inconclusive.
- Q: Max of xy with x + y = 100? → x = y = 50, value 2500.
- Q: What is the objective function in ML? → The cost/loss being minimized over the parameters.
---

## Lec 57: Constrained Optimization, Optimal solutions, Saddle point
### Key ideas
- Local maximum at (x₀,y₀): f(x,y) ≤ f(x₀,y₀) for all (x,y) in a small disk around it; local minimum: ≥. Global: holds on the whole domain.
- Necessary condition (first-order): if f is differentiable at an extremum, ∇f(x₀,y₀) = 0. Such a point is a critical point. Necessary but not sufficient.
- Second-derivative test: let D = f_xx f_yy − (f_xy)² = det H at the critical point.

| Condition | Conclusion |
|---|---|
| D > 0, f_xx > 0 | local minimum |
| D > 0, f_xx < 0 | local maximum |
| D < 0 | saddle point (neither) |
| D = 0 | test inconclusive |

- Link to definiteness of the (symmetric) Hessian: all eigenvalues > 0 ⇒ positive definite ⇒ local min; all < 0 ⇒ negative definite ⇒ local max; mixed signs ⇒ indefinite ⇒ saddle; ≥ 0 / ≤ 0 ⇒ semidefinite.
- Constrained problems (e.g. maximise xy subject to x+y = 100) can be reduced by substitution; general case uses Lagrange multipliers (convert to unconstrained).
### Worked example
f = x² + xy + y² − 3x: ∇f = (2x+y−3, x+2y) = 0 ⇒ (x,y) = (2,−1). H = [[2,1],[1,2]], D = 3 > 0, f_xx = 2 > 0 ⇒ local minimum.
### ML connection
- Training minimises a loss: set ∇L = 0 for critical points, use the Hessian to classify them.
- Positive definite Hessian ⇔ locally convex loss (e.g. least squares), so a critical point is the minimum.
- Deep-network loss surfaces have many saddle points (indefinite Hessian), a key difficulty for optimisers.
- Constrained optimisation appears in SVMs, PCA (unit-norm constraint) and regularised regression, solved via Lagrange multipliers.
### Quick recall
- Condition for a critical point? → ∇f = 0.
- D > 0 and f_xx > 0 means? → Local minimum.
- D < 0 means? → Saddle point.
- Hessian eigenvalues of both signs? → Indefinite, saddle point.
---

## Lec 58: Constrained optimization, Lagrange Multiplier
### Key ideas
- Constrained problem: optimize f(x,y) subject to g(x,y) = c (rewrite as g = 0). arg max / arg min return the argument (x,y) achieving the optimum, not the value.
- **Lagrange condition:** if f restricted to the smooth curve g = 0 has a local extremum at (x₀,y₀) and ∇g(x₀,y₀) ≠ 0, then ∃ λ with
  ∇f(x₀,y₀) = λ ∇g(x₀,y₀), together with g(x₀,y₀) = 0.
- Geometric meaning: ∇f ∥ ∇g at the optimum, i.e. the constraint curve is tangent to a level curve of f. λ is the **Lagrange multiplier**.
- Equivalent unconstrained form: L(x,y,λ) = f(x,y) + λ g(x,y) (sign convention of λ varies); set ∇ₓ,ᵧ,λ L = 0.
- Several constraints: ∇f = λ₁∇g₁ + λ₂∇g₂ (plus g₁ = g₂ = 0); one multiplier per constraint.
- Procedure: compute ∇f, ∇g → equate componentwise via λ → solve with constraint(s) → evaluate f.
- Linear constraints are planes/lines; the solution is where f's level sets just touch the constraint.
### Worked example
Min f = x² + 4y² − 2x + 8y s.t. x + 2y = 7. ∇f = (2x−2, 8y+8) = λ(1,2) → 2x−2 = λ, 4y+4 = λ → x = 2y + 3; constraint → y = 1, x = 5; f(5,1) = 27 (min).
Also: min x²+y²+z² s.t. x+y+z=1 → 2x=2y=2z=λ → x=y=z=1/3, f = 1/3. Two constraints (2x+y+2z=9, 5x+5y+7z=29) → minimum at (2,1,2), value 9.
### ML connection
- Lagrange multipliers turn constrained learning problems into unconstrained ones (basis of SVM duality, regularized/constrained regression, max-entropy models).
- PCA: maximize wᵀΣw subject to wᵀw = 1 is solved with a Lagrangian (next lecture).
- λ measures sensitivity of the optimum to the constraint (shadow price); regularization strength in ML plays a similar role.
### Quick recall
- Q: Lagrange condition? → ∇f = λ∇g at optimum, with g = 0.
- Q: Geometric meaning? → Gradients are parallel; level curve of f tangent to constraint.
- Q: Number of multipliers? → One per constraint.
---

## Lec 59: Revisiting Least squares, Principal Component Analysis
### Key ideas
- Matrix-derivative facts (f: ℝⁿ→ℝ, gradient as column):
  - ∂(xᵀb)/∂x = b
  - ∂(xᵀAx)/∂x = (A + Aᵀ)x; if A symmetric = 2Ax
- **Least squares via calculus.** Ax = b with b ∉ col(A) has no exact solution; minimize squared error
  E(x) = ‖b − Ax‖² = (b − Ax)ᵀ(b − Ax) = bᵀb − 2xᵀAᵀb + xᵀAᵀAx.
  ∇E = −2Aᵀb + 2AᵀAx = 0 → **normal equations** AᵀA x* = Aᵀb → x* = (AᵀA)⁻¹Aᵀb (when AᵀA invertible).
  Same result as projecting b onto col(A) (linear-algebra view); b̂ = Ax*.
- **PCA via Lagrange multipliers.** Project data: x = wᵀ(y − b), maximize variance of x subject to wᵀw = 1.
  - Variance of projection = wᵀΣw, Σ = (1/N) Σᵢ (yᵢ − ȳ)(yᵢ − ȳ)ᵀ (covariance matrix, symmetric PSD).
  - L(w,λ) = wᵀΣw − λ(wᵀw − 1) → ∇_w L = 2Σw − 2λw = 0 → **Σw = λw** (eigenvector equation).
  - Substituting: variance = wᵀΣw = λ. So choose the eigenvector with the **largest eigenvalue** → first principal axis; next components are the next eigenvectors (orthogonal, since Σ symmetric).
  - Σ is n×n symmetric → up to n orthonormal eigenvectors; the largest eigenvalue picks the best one.
### ML connection
- Least squares = linear regression (OLS); normal equations are its closed-form solution, ∇E = 0 is the same condition gradient descent seeks iteratively.
- PCA = dimensionality reduction by projecting onto maximum-variance directions; eigenvalue λᵢ = variance captured by component i.
- Shows linear algebra (projection, eigenvectors) and calculus (gradients, constraints) give the same answers.
### Quick recall
- Q: Normal equations? → AᵀA x = Aᵀb.
- Q: Gradient of xᵀAx for symmetric A? → 2Ax.
- Q: Which eigenvector gives the first principal component? → Covariance eigenvector with the largest eigenvalue; variance along it = λ.
---

## Lec 60: Minimizing the Cost Function: Gradent Descent Algorithm
### Key ideas
- Learning = minimizing a cost function E(ω) over the parameter vector ω ∈ ℝⁿ (fitting the model to data).
- Properties of E: scalar-valued, multivariate; depends on parameters **and** the training data; assumed continuous and twice differentiable (gradient ∇E and Hessian H exist).
- Least-squares cost for regression: E(ω) = Σᵢ₌₁ᴺ (yᵢ − tᵢ)², yᵢ = f(ω, xᵢ), tᵢ = target.
- Linear model → single (global) minimum. Hierarchical/composite models (e.g. neural nets, f = g(η, h(θ,x))) → many local minima; ω is the joint vector of all parameters.
- Theory: minimum at ω̂ needs ∇E(ω̂) = 0 and H(ω̂) positive definite (gradient = 0 alone also holds at maxima/saddles).
- Practice: ∇E(ω̂) = 0 usually cannot be solved in closed form → iterate.
- ∇E points to steepest **increase**; move opposite to it.
- **Gradient descent:** start at random ω⁽⁰⁾, repeat
  ω⁽ᵗ⁺¹⁾ = ω⁽ᵗ⁾ − η ∇E(ω⁽ᵗ⁾); stop when ∇E ≈ 0.
- Without η, large gradients overshoot and diverge; **learning rate η** scales the step to give controlled descent.
- Converges to a stationary point (possibly a local, not global, minimum): at ∇E = 0 the update stops.
- E(ω̂) quantifies the final model's error.
### ML connection
- This is how nearly all ML models are trained (linear/logistic regression, neural networks).
- η is a key hyperparameter: too large → divergence, too small → slow.
- Non-convex losses (deep nets) have many local minima/saddles, so initialization matters.
### Quick recall
- Q: Gradient descent update? → ω⁽ᵗ⁺¹⁾ = ω⁽ᵗ⁾ − η∇E(ω⁽ᵗ⁾).
- Q: Why subtract the gradient? → It points to steepest increase of error.
- Q: Why can GD get stuck? → ∇E = 0 at local minima, so the step vanishes.
---

## Lec 61: Variants of the Gradient Descent Algorithm
### Key ideas
- Escape local minima: run GD from many random starts, compare E at each converged point, keep the lowest (costs more compute).
- Write the update abstractly: ω⁽ᵗ⁺¹⁾ = ω⁽ᵗ⁾ + Δω⁽ᵗ⁾. Variants differ in how Δω is chosen.
- **Stochastic GD (SGD):** E(ω) = Σᵢ Eᵢ(ω) and gradient is linear, so ∇E = Σᵢ ∇Eᵢ.
  Replace the full gradient by the gradient at one randomly chosen sample i: Δω = −η ∇Eᵢ(ω⁽ᵗ⁾).
  - Cheap per step (full E and ∇E need the entire dataset, a bottleneck for big data and huge models).
  - Randomness (noise) lowers the chance of getting stuck in a local minimum.
- Variants so far: (1) Δω = −∇E (no learning rate), (2) Δω = −η∇E (plain GD), (3) SGD. All use only gradients → **first-order methods**.
- **Second-order (Newton) method:** second-order Taylor expansion about ω⁽ᵗ⁾:
  E(ω) ≈ E(ω⁽ᵗ⁾) + Δωᵀ∇E + ½ ΔωᵀHΔω. Minimize w.r.t. Δω: ∇E + HΔω = 0 →
  **Δω = −H⁻¹∇E**, so ω⁽ᵗ⁺¹⁾ = ω⁽ᵗ⁾ − H(ω⁽ᵗ⁾)⁻¹∇E(ω⁽ᵗ⁾). Uses curvature; needs H invertible.
- Computing and inverting H is expensive → **quasi-Newton** methods (BFGS, L-BFGS) approximate/update H (or its inverse) each iteration; L-BFGS limits memory use.
### ML connection
- SGD and mini-batch SGD (plus momentum/Adam) are the standard optimizers for deep learning.
- Newton/quasi-Newton (L-BFGS) are used for smaller models such as logistic regression, where Hessians are tractable.
- For least squares, one Newton step on the quadratic loss recovers the normal-equation solution exactly.
### Quick recall
- Q: SGD step? → ω ← ω − η∇Eᵢ(ω) for a random sample i.
- Q: Newton step? → Δω = −H⁻¹∇E.
- Q: Why quasi-Newton? → Avoid computing/inverting the full Hessian.
---

## Lec 62: Neural Networks , Perceptron
### Key ideas
- Threshold logic: y = 1 if Σxᵢ ≥ θ else 0. McCulloch–Pitts neuron = crude model of a biological neuron (dendrites = inputs, cell body = sum/process, axon = output).
- Weighted inputs: Σwᵢxᵢ; weights express importance of each input. Learning ≈ discovering the weights (plus adaptation/memory).
- General unit: g(x) = Σwᵢxᵢ (input side), then activation f: z = g(x), y = f(z). Activation functions: step/threshold, others (smooth, etc.).
- **Perceptron:** include bias b as weight w₀ with x₀ ≡ 1: Σᵢ₌₀ⁿ wᵢxᵢ = wᵀx, with w = (b, w₁..wₙ), x = (1, x₁..xₙ).
  y = +1 if wᵀx > 0; y = −1 if wᵀx ≤ 0.
- Perceptron convergence theorem: for linearly separable data, the perceptron learning rule finds separating weights in finitely many updates.
- A single McCulloch–Pitts/perceptron unit can realize AND, OR, NOT but not XOR (not linearly separable); this stalled early neural-net work.
### ML connection
- Perceptron is the building block of neural nets; wᵀx + b is the linear layer.
- "Learning = finding weights" is the core of ML training (via gradient descent, previous lectures).
- Activation functions (sigmoid, ReLU, tanh) add nonlinearity; the hard threshold is not differentiable, so gradient training uses smooth ones.
- Perceptron is a linear classifier with decision boundary wᵀx = 0.
### Quick recall
- Q: Perceptron output rule? → y = +1 if wᵀx > 0, else −1 (bias folded in via x₀ = 1).
- Q: Why can't one perceptron compute XOR? → XOR is not linearly separable.
- Q: Role of activation function? → Transforms the weighted sum into the output.
---

## Lec 63: Multilayer Layer Perceptron
### Key ideas
- A single perceptron w₁x₁ + w₂x₂ − b ≥ 0 splits the plane by a line (e.g. 3x₁ + 4x₂ = 7); in n dimensions a hyperplane. So it is a **linear classifier**: only linearly separable data.
- Non-linearly separable data: combine several lines (L₁, L₂, L₃) and take the intersection of half-spaces → region classification. Each perceptron = one line; **three layers** can carve arbitrary regions.
- Interconnected perceptrons: output of one feeds another, yᵢ = sign(Σⱼ≠ᵢ wᵢⱼyⱼ) (+ bias, own activation). Scaling to many units/layers (even 3D arrays, i.e. tensors) → deep networks; GPUs/TPUs process these in parallel.
- **MLP structure:** input layer → hidden layer(s) → output layer. Hidden layers are not directly seen from input/output.
  - One weight matrix per layer: W⁽¹⁾ (input→hidden, e.g. 3×3 = 9 weights), W⁽²⁾ (hidden→output).
  - More layers → more capability but also higher training cost.
- Training: adjust all weights wᵢⱼ over many **epochs** (full passes through the training data); done with the **backpropagation** algorithm (next lecture).
- Deep learning = many (hundreds of) layers.
### ML connection
- MLP forward pass: a⁽ˡ⁾ = f(W⁽ˡ⁾a⁽ˡ⁻¹⁾ + b⁽ˡ⁾), repeated matrix-vector products plus nonlinearities, which is why linear algebra dominates ML computation.
- Hidden layers learn nonlinear features; MLPs solve XOR-like problems a single perceptron cannot.
- Epochs, weight matrices and backprop (chain rule of matrix calculus) tie directly to gradient descent training.
### Quick recall
- Q: What does a single perceptron's decision boundary look like? → A hyperplane wᵀx = 0.
- Q: Why add hidden layers? → To combine linear separators and represent non-linearly separable regions.
- Q: Shape/role of layer weights? → One matrix per layer mapping previous layer's outputs to the next layer's inputs.
---

## Lec 64: Back Propagation Algorithm
### Key ideas
- Goal: make ŷ → y over epochs, i.e. error e = y − ŷ → 0. Learning is slow; "good answer" = acceptably small error, not zero.
- Use squared error L = e² (≥ 0, symmetric, convex in the weights) so the gradient is well behaved. Minimum where dL/dw = 0.
- Gradient descent: move opposite to the gradient. w_new = w_old + Δw, with Δw = −α ∂L/∂w; α = learning rate (small, e.g. 0.01; too large overshoots, too small is slow). Momentum can speed this up.
- Same idea as Widrow–Hoff / LMS adaptive filters (Gauss least squares): weights start small and random (not zero), updated until E² is minimal.
- Single neuron ŷ = wx + b, L = (y − wx − b)²:
  - ∂L/∂w = (∂L/∂e)(∂e/∂w) = 2e · (−x) = −2x(y − ŷ)
  - ∂L/∂b = 2e · (−1) = −2(y − ŷ)
  - Update w ← w + 2αx·e, b ← b + 2α·e; repeat until L < threshold.
- Two-layer chain (x → z₁,a₁ → z₂,a₂ → ŷ): ∂L/∂W₂ = ∂L/∂e · ∂e/∂ŷ · ∂ŷ/∂z₂ · ∂z₂/∂W₂. Compute the output layer first, then propagate back to W₁, b₁ (chain rule over many functions = multivariable calculus).
- Back-prop = sequence of computations from input to loss; every step must be differentiable → use sigmoid/Gaussian activations, not hard limiters.
- One epoch = forward pass + backward gradient pass + update of all W_ij, b_i in all layers; typically 10⁴–10⁵ epochs.
- Deep nets: 100–200 layers × 100–200 neurons, fully or partially connected (some W_ij = 0) ⇒ millions of partial derivatives (hence GPUs/CUDA). Output layer has one unit per class (e.g. 10 for digits 0–9).
- Recap: threshold logic → neuron → perceptron (a hyperplane separator) → MLP (complex boundaries) → back-prop trains it.
### Worked example
ŷ = wx + b, L = (y − ŷ)²: ∂L/∂w = −2x e, ∂L/∂b = −2e, so w ← w + 2αxe, b ← b + 2αe.
### ML connection
- Back-prop is the chain rule applied to a loss over a computation graph; it is how every neural network is trained.
- Gradient descent/SGD with learning rate α is the core optimizer; the squared loss gives least-squares regression as a special case.
- Differentiable activations are required so gradients flow through every layer.
- Cost scales with number of weights, so deep learning needs parallel hardware.
### Quick recall
- Why square the error? → Non-negative, symmetric, convex/differentiable, so gradients are usable.
- Weight update rule? → w ← w − α ∂L/∂w.
- For ŷ = wx+b with squared loss, ∂L/∂w? → −2x(y − ŷ).
- Why not a hard-limiter activation? → Not differentiable; gradients cannot propagate.
---

## Lec 65: Data and Patterns
### Key ideas
- CCR = Clustering, Classification, Regression: the methods behind ~95% of AI/ML/data-science work.
- Old approach: problem → model (differential equations etc.) → solution. Modern approach: problem → large quantity of data → qualitative extraction + optimization → optimal solution. This is machine learning.
- Quality, sufficient data is rare; quantity is cheap (sensors, IoT, streams, legacy stores) ⇒ extract quality from quantity.
- ML = machine (hardware: GPU/TPU; systems: algorithms + software) + learning (data + domain knowledge → interpretation).
- ML ≈ pattern recognition: finding a "needle in a haystack" (a pattern of a few thousand points among millions).
- Data types:
  | Data | Task | Example |
  |---|---|---|
  | Labeled (annotated) | Classification (supervised) | yellow eye → jaundice |
  | Unlabeled | Clustering (unsupervised) | "fever", red eye (many causes) |
  | Partially labeled / incomplete | semi-supervised (not covered) | |
- Labeled pipeline: extract/select features → select/design classifier (a separating boundary) → train → test → if bad, change features, classifier, or training; may fuse several classifiers.
- Unlabeled pipeline: cluster ("birds of a feather") → choose number of clusters → tentatively label clusters → continue as classification. If all fails, question the data source or resample.
- Fusion / panel of classifiers: combine opinions with weights (second opinion, interview panel).
- Domain knowledge decides which features matter.
### ML connection
- Supervised vs unsupervised learning is decided by whether labels exist.
- Feature extraction/selection and train–test iteration are the standard ML workflow.
- Ensembles (fusion of classifiers) usually beat a single classifier.
- Data quality and sufficiency, not just model choice, limit performance.
### Quick recall
- Labeled data → ? Unlabeled → ? → Classification; clustering.
- Modern ML recipe? → Large data + feature extraction + optimization → optimal solution.
- What is classifier fusion? → Weighted combination of several classifiers' outputs.
---

## Lec 66: Classification and a simple binary classifier
### Key ideas
- Pipeline: data space → feature space → decision/event space (e.g. ATM: features of the user → release money or error). Work in feature space when labels are good.
- Careful feature selection ⇒ classes separate well ⇒ a simple classifier (line y = mx + b, hyperplane) suffices.
- If data is not separable (e.g. inner vs outer spiral), do not build a complicated classifier; transform the problem (like a Laplace transform simplifies a differential equation) so a simple classifier works.
- n-class problem → break hierarchically into two-class problems (more stable). Focus on binary classification.
- Boys vs girls by height (one feature): a threshold t classifies "height > t ⇒ boy".
  - t = 65: boys 100% correct, 13 of 18 girls wrong. t = 79: girls 100% correct, 21 of 28 boys wrong.
  - Best t ≈ 69–71 minimizes total error (found by trying all thresholds); both classes still have some error.
- Visualize first: histogram of counts vs feature value shows the overlap of the class distributions.
- More features lower error: height ⇒ + weight (line in 2D, ~90%) ⇒ + BMI (plane in 3D, ~94%). Caution: small sample, overfitting; train/test split needed.
- The most obvious feature is not necessarily the best; expertise guides feature choice.
- Clustering is used when there are no labels. Fusion of classifiers (e.g. weights 30/40/30%) gives better results than one classifier.
### Worked example
Height threshold classifier: total error = misclassified boys + misclassified girls; scan t and pick the t with minimum total error (≈ 69 or 71).
### ML connection
- Threshold on one feature is the simplest decision stump; a hyperplane in d features is a linear classifier (perceptron, logistic regression, SVM).
- Minimizing total misclassification error over a parameter (threshold) is empirical risk minimization.
- Feature engineering/transformation (or kernels) makes complex data linearly separable.
- One-vs-rest / hierarchical splitting extends binary to multi-class.
### Quick recall
- Why prefer simple classifiers? → Generalize better, stable, easy to implement.
- Why can one feature not give 100% accuracy? → Class distributions overlap; add features.
- How to handle n classes? → Split hierarchically into binary problems.
---

## Lec 67: Classification, Clustering Techniques
### Key ideas
- Labeled data → supervised learning (classification); unlabeled → unsupervised (clustering). Most real data is unlabeled.
- Data split into training x%, testing y%, validation z% with x + y + z = 100%. Reshuffling the splits (m-fold / k-fold cross-validation, 3–4 times) gives more reliable estimates. Final validation ideally on an external third-party dataset.
- Performance behaviour:
  - Error vs number of features: improves, then worsens ⇒ an optimal number of features exists (too many → overfitting, too few → underfitting).
  - Error vs training time: training error keeps falling, test/validation error turns up later ⇒ stop training at the test/validation minimum (early stopping).
  - Training performance alone is not a reliable indicator.
- Clustering: number of clusters k lies between 1 (all in one) and n (each point alone), both wrong.
- Objective criteria: intra-cluster distance small, inter-cluster (centroid) distance large. Equivalent: minimize intra-distance and maximize inter-distance (minimax).
- Similarity s(xᵢ, xⱼ) large when similar (e.g. cosine/correlation); dissimilarity d(xᵢ, xⱼ) small when similar (a distance metric).
- Simple algorithm (K-means style): pick k random centroids C₁…C_k, assign points within radius ε, update/merge, iterate; try different k.
- Limitation: centroid/radius ⇒ circular (spherical) clusters. Better: hierarchical clustering, mixture models.
- After clustering, assign labels to clusters and proceed as supervised classification.
### ML connection
- Train/validation/test splits and cross-validation are standard for model selection and avoiding overfitting.
- K-means and Gaussian mixture models are the main clustering methods; distance metrics (Euclidean, cosine) define similarity.
- Choosing k (elbow, silhouette) is a model-selection problem.
- Overfitting/underfitting is the bias–variance trade-off.
### Quick recall
- Why split data three ways? → Train fits, test checks, validation gives unbiased final assessment.
- Good clustering criterion? → Small intra-cluster distance, large inter-cluster distance.
- Weakness of centroid-based clustering? → Only roughly circular/convex clusters.
---

## Lec 68: Linear Regression: Line of best fit
### Key ideas
- Fitting a curve via linear algebra: a quadratic p(x) = a₀ + a₁x + a₂x² through (a,y_a), (b,y_b), (c,y_c) is y = Ax with Vandermonde matrix A = [1 x x²] rows. det A = (a−b)(b−c)(c−a) ≠ 0 for distinct points ⇒ a unique quadratic. Repeated x ⇒ det = 0 ⇒ no unique solution.
- Terms: x = input / independent / explanatory; Y = response / dependent.
- Simple linear regression model: Y = β₀ + β₁x + ε, with random error E[ε] = 0. So for each x, Y is a random variable with E[Y] = β₀ + β₁x; the model is linear in the mean.
- β₀, β₁ unknown, estimated from data (xᵢ, yᵢ), i = 1..n. Prediction ŷᵢ = β̂₀ + β̂₁xᵢ; residual εᵢ = yᵢ − ŷᵢ.
- Least-squares estimators minimize Σεᵢ²:
  - β̂₁ = Σ(xᵢ − x̄)(yᵢ − ȳ) / Σ(xᵢ − x̄)²
  - β̂₀ = ȳ − β̂₁x̄
- Linear algebra view: y ≈ Aβ with A = [1 x] (n×2, tall). If ≥ 2 distinct x then columns are independent, rank 2, and β̂ = (AᵀA)⁻¹Aᵀy.
  - AᵀA = [[n, 1ᵀx],[1ᵀx, xᵀx]] (Gram matrix), Aᵀy = [1ᵀy, xᵀy]ᵀ.
  - Inverse = 1/(n xᵀx − (1ᵀx)²) · [[xᵀx, −1ᵀx],[−1ᵀx, n]]; dividing by n² exposes mean(x), mean(x²), mean(y), mean(xy).
- Result: β̂₁ = ρ σ_y/σ_x, β̂₀ = ȳ − β̂₁x̄, ρ = correlation coefficient.
- Regression line: ŷ = ȳ + ρ(σ_y/σ_x)(x − x̄). Passes through (x̄, ȳ).
- Sample geometry: ρ = (x − x̄1)ᵀ(y − ȳ1)/(n σ_x σ_y); σ = ‖x − x̄1‖/√n.
### Worked example
Quadratic through 3 points: [y_a,y_b,y_c]ᵀ = Vandermonde · [a₀,a₁,a₂]ᵀ; unique iff a,b,c distinct.
### ML connection
- Linear regression is the baseline supervised model; the normal equations AᵀAβ = Aᵀy are the least-squares solution (pseudo-inverse A⁺y).
- A is the design matrix (a column of 1s for the bias plus feature columns); multiple regression generalizes with more columns.
- Rank/independence of columns ⇒ no multicollinearity; otherwise AᵀA is singular (use ridge/pseudo-inverse).
- Squared loss + gradient descent also solves it; ρ links regression to correlation/covariance.
### Quick recall
- Formula for β̂₁? → ρσ_y/σ_x = Σ(x−x̄)(y−ȳ)/Σ(x−x̄)².
- Normal-equation solution? → β̂ = (AᵀA)⁻¹Aᵀy.
- When is AᵀA invertible here? → At least 2 distinct x values (rank 2).
---

## Lec 69: Logistic Regression
### Key ideas
- Linear regression recap: ŷ = β₀ + βᵀx, x, β ∈ ℝⁿ, for quantitative response. For a binary response (y ∈ {0,1}: yes/no, loan approved, admission) use a different model. Explanatory variables may be numerical or categorical.
- Bernoulli Y: P(Y=1) = p, E[Y] = p. n independent trials ⇒ Binomial(n, p).
- Odds: odds(yes) = p/(1−p), odds(no) = (1−p)/p. Example: 150 of 200 say yes ⇒ p̂ = 3/4, odds = 3:1. Inverse: p = odds/(1 + odds). p̂ is a sample estimate of the population proportion p.
- Naive model p = β₀ + β₁x fails: x ranges over ℝ so p leaves [0,1].
- Fix: model the log-odds (logit) linearly: ln(p/(1−p)) = β₀ + β₁x. Exponentiating: p/(1−p) = e^(β₀+β₁x).
- Solve for p: p = σ(β₀ + β₁x) = 1/(1 + e^(−(β₀+β₁x))), sigmoid σ(z) = 1/(1+e^(−z)) ∈ (0,1).
- Logistic regression = linear regression (the logit, any real value) + sigmoid. Logit > 0 ⇔ p > 0.5 (predict pass/yes); logit < 0 ⇔ p < 0.5 (fail/no).
- Decision rule: predict class 1 if p > threshold (usually 0.5). Decision boundary β₀ + βᵀx = 0 is a line (2D) / hyperplane.
- Construction of sigmoid: exp makes positive, negate the exponent, add 1 to avoid division by zero and keep the reciprocal in (0,1).
### Worked example
Hours studied → pass/fail: fit z = β₀ + β₁·hours; P(pass) = σ(z); predict pass when σ(z) > 0.5, i.e. z > 0.
### ML connection
- Logistic regression is the standard binary classifier and the building block of neural nets (a sigmoid neuron).
- Fitted by maximum likelihood (cross-entropy loss) with gradient descent rather than closed-form least squares.
- Logit is the output "score" before softmax/sigmoid; softmax generalizes to multi-class.
- Widely used in biostatistics, credit scoring, admissions.
### Quick recall
- Why not regress p directly on x? → Predictions leave [0,1].
- Logit definition? → ln(p/(1−p)).
- Logistic model for p? → p = 1/(1 + e^(−(β₀+β₁x))).
---

## Lec 70: Course Summary, Credits & Acknowledgments
### Key ideas
- Three pillars of ML math: linear algebra, probability and statistics, multivariable calculus and optimization.
- Linear algebra: fields, vector spaces, subspaces, basis, span, dimension. A linear transformation is determined by its action on a basis; it preserves 0 (superposition + homogeneity). Kernel (null space) and range are subspaces.
- Matrix Aₘₓₙ: x ∈ ℝⁿ ↦ b ∈ ℝᵐ. Four fundamental subspaces: N(A), C(Aᵀ) (row space) in ℝⁿ, and C(A), N(Aᵀ) in ℝᵐ. N(A) ⊥ C(Aᵀ) and C(A) ⊥ N(Aᵀ) (orthogonal complements).
- Eigenvalues/eigenvectors: Av = λv; A = PDP⁻¹, Aᴺ = PDᴺP⁻¹. Real symmetric A has real eigenvalues, orthogonal eigenvectors, A = PDPᵀ = Σλᵢuᵢuᵢᵀ (spectral decomposition).
- Projections: matrices symmetric and idempotent (P² = P). V = W ⊕ W⊥, dim W + dim W⊥ = dim V, Pythagoras ‖v‖² = ‖w‖² + ‖w⊥‖²; orthogonal projection gives minimum error. Gram–Schmidt gives orthonormal bases (a zero output signals dependence).
- Rectangular A: use AᵀA and AAᵀ (same rank). SVD A = UΣVᵀ = Σσᵢuᵢvᵢᵀ (sum of rank-1 outer products); pseudo-inverse gives the least-squares solution (project b onto C(A)).
- PCA: eigenvectors of the covariance matrix; dominant directions = maximum variance. SVM: boundary classifier.
- Probability: sample space, σ-algebra, probability measure; conditional probability, independence, total probability, Bayes: posterior = likelihood × prior / evidence. Random variables (PMF, PDF, CDF, moments); Bernoulli, binomial, geometric, uniform, exponential, normal. Joint distributions, covariance, correlation coefficient (unit-free, linear relation). Sample geometry. Markov and Chebyshev inequalities, CLT.
- Covariance matrix: real symmetric, positive semidefinite, diagonalizable, nonnegative diagonal (variances), det ≥ 0.
- Calculus/optimization: gradient, directional derivative, Jacobian, Hessian, matrix derivatives (numerator/denominator layout), constrained/unconstrained optimization, Lagrange multipliers, gradient descent and SGD.
- Final weeks: perceptron, neural networks, back-propagation; classification, clustering, linear and logistic regression.
### ML connection
- Data matrix, features and rank ⇒ linear algebra; PCA/SVD ⇒ dimensionality reduction.
- Probability underlies Bayes classifiers, likelihoods, noise models, generalization bounds.
- Gradients and optimization train every model; back-prop is the chain rule.
- Regression/classification tie all three pillars together (least squares, MLE, gradient descent).
### Quick recall
- Four fundamental subspaces? → N(A), C(Aᵀ) in ℝⁿ; C(A), N(Aᵀ) in ℝᵐ.
- SVD form? → A = UΣVᵀ = Σσᵢuᵢvᵢᵀ.
- Bayes theorem in words? → Posterior = likelihood × prior / evidence.
---

