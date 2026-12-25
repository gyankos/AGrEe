// AGrEe.g4 - the AGrEe program language: mathematical expressions that lower to graph nodes.
//
// One grammar for both parsers (C++ server, TypeScript editor). Symbols come in two spellings, UTF-8 and LaTeX-like, with no formula delimiters: `Σ_j`, `\sum_j`, `⊙`, `\odot`, `∧_P`, `\wedge_P`.
// A statement is `name := expression` or an expression alone (it gets an implicit node); `=` compares. Every operator of the node catalogue has a notation (see NOTATION.md); the operators whose
// notation "is the API" are called as `Name(T1, ..., Tn; param=value, ...)`.
// Index notation names the axes: `Y[i,k] := Σ_j A[i,j] B[j,k]` is an EinsteinSum, `Σ_i T[i,j]` an Aggregate, `Y[j,i] := X[i,j]` a Permute. Time indices inside a loop: `h[t] := tanh(W h[t-1] + U x[t])`.
// Structure (the editor's spec):  program NAME: in? par? states? body out? training
grammar AGrEe;

// ---------------------------------------------------------------------------------------------------------------- program
program      : NL* PROGRAM name=ident ':' NL+ inSec? parSec? statesSec? body outSec? trainingSec? EOF ;

inSec        : IN ':' NL* tensorDecl+ ';' NL* ;
parSec       : PAR ':' NL* parDecl+ ';' NL* ;
statesSec    : STATES ':' NL* parDecl+ ';' NL* ;
tensorDecl   : (STATIC | GRAD? SEQUENCE) name=ident shape NL* ;
parDecl      : (ZERO | RAND (WITH SEED seed=INT)? (SCALE scale=number)?) (GRADLESS | GRAD)? name=ident shape NL*
             | (GRADLESS | GRAD)? name=ident shape? ASSIGN matrix NL* ;                     // its cells: gradless C [1,h] := [0, 2.5, 0]
matrix       : '[' NL* row (';' NL* row)* NL* ']' ;                                       // rows separated by `;`, drawn as a matrix by the editor
row          : signedNum (',' NL* signedNum)* NL* ;
shape        : '[' dim (',' dim)* ']' | INT_T | FLOAT_T ;
dim          : INT | ident ;

// ---------------------------------------------------------------------------------------------------------------- body
body         : (statement | NL)* ;
statement    : assignment stmtEnd | expr stmtEnd | loop ;
stmtEnd      : (';' NL*)? NL+ | ';' ;                              // a closing `;` is optional; it also separates two statements of one line
assignment   : lhs ASSIGN NL* expr ;
lhs          : ident ('[' indexList ']')* ;
loop         : (FIXPOINT | RECURRENT) WARM_START? LOOP (TOL number)? (FOR STEPS INT)? (DO STEPS)? NL+
               body
               END LOOP (THROW '@' ident ident)? NL* ;

// ---------------------------------------------------------------------------------------------------------------- expressions (loosest first)
expr         : IF cond=expr THEN a=expr ELSE b=expr          # IfThenElse
             | implExpr                                        # Plain
             ;
implExpr     : orExpr (IMPL sub? NL* implExpr)? ;             // ⇒_L / ⇒_G ; right associative
orExpr       : andExpr ((OR | LOR | TOR) sub? NL* andExpr)* ; // ∨_P ∨_G (crisp ∨ without subscript), ⊕_ε (Łukasiewicz), ∨̃
andExpr      : cmpExpr ((AND | LAND | TAND) sub? NL* cmpExpr)* ; // ∧_P ∧_G, ⊗, ∧̃
cmpExpr      : addExpr (cmpOp sub? addExpr)? ;                // Filter: x > c ; subscript = temperature
addExpr      : mulExpr ((PLUS | MINUS) NL* mulExpr)* ;        // CellWiseSum / ScalarAlgebra
mulExpr      : prodExpr ((ODOT | CDOT | DIV) NL* prodExpr)* ; // Hadamard / ScalarAlgebra
prodExpr     : MINUS prodExpr | unaryExpr+ ;                    // juxtaposition: matrix product, einsum product, scalar product. A minus only leads a product (`-A B`), so `a - b` is always a subtraction
unaryExpr    : NOT unaryExpr                                   # Not
             | reducer axes? prodExpr                          # Reduce      // Σ_j, Π_{i,j}, max_i, min_i, ∀_i, ∃_i ; no axes: all of them
             | powExpr                                         # Power
             ;
reducer      : SUM | PROD | MAX | MIN | FORALL | EXISTS ;
axes         : '_' (ident | INT | '{' axis (',' axis)* '}') ;
axis         : ident | INT ;
powExpr      : postfix (SUP2 | '^' powArg)? ;                  // x², e^x -> Exp, 2^x -> Exp2, x^2 -> Square
powArg       : INT | FLOAT | ident | '{' expr '}' ;
postfix      : atom ('[' indexList ']')* ;                    // time index and axis labels: h[t-1][j] ; slice: T[dim; start:end]
indexList    : indexItem (',' indexItem)* (';' sliceSpec)? ;
indexItem    : ident ((PLUS | MINUS) INT)? | INT | expr ;          // an axis name (A[i,j], h[t-1]) or a VALUE that selects cells: A[1,0], A[v], A[v+1], A[h,0] (decided when lowering)
sliceSpec    : INT? ':' INT? ;

atom         : number                                          # Num
             | ident '(' NL* callArgs? NL* ')'                 # Call        // Name(T1,...,Tn; param=value, ...); listed before Name so `ReLU(A)` is a call (a declared tensor followed by a parenthesis is a product, decided when lowering)
             | ident                                           # Name
             | fn atom                                         # MathFn      // ln x, log₂ x, tanh x : one argument
             | SQRT atom                                       # Sqrt
             | SQRT '{' expr '}'                               # Sqrt
             | BAR NL* expr NL* BAR                            # Abs
             | '(' NL* expr NL* ')'                            # Paren
             | '[' expr ']' '_' '{' signedNum '}' '^' '{' signedNum '}'   # ClipBracket
             | '[' NL* exprRow (';' NL* exprRow)* NL* ']'          # Literal   // a tensor written out: [h, 0], [A[v], A[v+1]], [1,2,3; 4,5,6]
             ;
exprRow      : expr (',' NL* expr)* NL* ;
fn           : LN | LOG2 | LOG10 | TANH ;
callArgs     : exprList (';' paramList?)? | ';' paramList? ;
exprList     : expr (',' NL* expr)* ;
paramList    : param (',' NL* param)* ;
param        : name=paramName '=' paramValue ;
paramValue   : signedNum | STRING | paramName | TRUE | FALSE | '[' (listItem (',' listItem)*)? ']' | cmpOp ;
listItem     : signedNum | paramName ;                             // a name: a size, a number or a constant vector
cmpOp        : GT | GE | LT | LE | EQ | '=' | NE ;                  // '=' is also the token of `name=value`, so EQ alone never matches a single `=`
sub          : '_' (ident | number | '{' (ident | number) '}') ;
signedNum    : MINUS? number ;
number       : INT | FLOAT ;

// ---------------------------------------------------------------------------------------------------------------- out / training
outSec       : OUT ':' NL* outItem+ ;
outItem      : (id=ident ASSIGN)? (DENSE | COO | STREAM)? paramName '(' NL* tensorList NL* ')' optParams? NL*   // optimizer(losses){...} or loss(pred, target){...}: told apart by the catalogue. `slow := AdamW(a){...}` names the optimizer
             | ident NL* ;                                                                // a tensor to return
tensorList   : ident (',' NL* ident)* ;
optParams    : '{' NL* (optParam (',' NL* optParam)*)? NL* '}' ;
optParam     : name=paramName '=' signedNum ;

trainingSec  : TRAINING WITH (INT STEPS)? (LOGGING EVERY INT STEPS)? (MAX NORM number)? gradClip? NL* trackSec? ;
gradClip     : GRAD CLIP (CONTRIBUTION gradValue)? (NODE gradValue)? NL* ;
gradValue    : OFF | INF | number ;
trackSec     : TRACK ':' tensorList NL* ;

// The names of the engine (parameters `weight_decay`, losses `cross_entropy`) contain `_`; the names of a program never do: there `_` only starts a subscript (Σ_j, max_i, ∧_P).
paramName    : paramWord ('_' paramWord)* ;
paramWord    : ident | MAX | MIN | GRAD ;
// soft keywords are usable as names
ident        : ID | WITH | SEED | SCALE | GRADLESS | TOL | FOR | STEPS | DO | THROW | LOGGING | EVERY | NORM | CLIP | CONTRIBUTION | NODE | OFF | INF ;

// ---------------------------------------------------------------------------------------------------------------- lexer
PROGRAM: 'program'; IN: 'in'; PAR: 'par'; STATES: 'states'; OUT: 'out'; TRACK: 'track'; STATIC: 'static'; SEQUENCE: 'sequence'; GRAD: 'grad'; ZERO: 'zero'; RAND: 'rand';
FIXPOINT: 'fixpoint'; RECURRENT: 'recurrent'; WARM_START: 'warm-start'; LOOP: 'loop'; END: 'end'; TRAINING: 'training'; IF: 'if'; THEN: 'then'; ELSE: 'else';
DENSE: 'dense'; COO: 'coo'; STREAM: 'stream'; INT_T: 'int'; FLOAT_T: 'float'; TRUE: 'true'; FALSE: 'false'; MAX: 'max'; MIN: 'min';
WITH: 'with'; SEED: 'seed'; SCALE: 'scale'; GRADLESS: 'gradless'; TOL: 'tol'; FOR: 'for'; STEPS: 'steps'; DO: 'do'; THROW: 'throw'; LOGGING: 'logging'; EVERY: 'every';
NORM: 'norm'; CLIP: 'clip'; CONTRIBUTION: 'contribution'; NODE: 'node'; OFF: 'off'; INF: 'inf';

SUM: 'Σ' | '∑' | '\\sum';  PROD: 'Π' | '∏' | '\\prod';  FORALL: '∀' | '\\forall';  EXISTS: '∃' | '\\exists';
AND: '∧' | '\\wedge';  OR: '∨' | '\\vee';  NOT: '¬' | '\\neg' | '\\lnot';  IMPL: '⇒' | '\\Rightarrow' | '\\implies';
TAND: '∧\u0303' | '\\tilde\\wedge';  TOR: '∨\u0303' | '\\tilde\\vee';  LAND: '⊗' | '\\otimes';  LOR: '⊕' | '\\oplus';
ODOT: '⊙' | '\\odot';  CDOT: '·' | '\\cdot' | '*';  DIV: '/';  PLUS: '+';  MINUS: '-';
SQRT: '√' | '\\sqrt';  LN: 'ln' | '\\ln';  LOG2: 'log₂' | '\\log_2' | '\\log_{2}';  LOG10: 'log₁₀' | '\\log_{10}';  TANH: 'tanh' | '\\tanh';
SUP2: '²';  BAR: '|' | '\\lvert' | '\\rvert';
GE: '>=' | '≥' | '\\ge';  LE: '<=' | '≤' | '\\le';  NE: '!=' | '≠' | '\\ne';  EQ: '==';  GT: '>';  LT: '<';
ASSIGN: ':=' | '≔';

STRING : '"' (~["\r\n])* '"' ;
FLOAT  : DIGITS '.' DIGITS? EXP? | '.' DIGITS EXP? | DIGITS EXP ;
INT    : DIGITS ;
ID     : [A-Za-z\u0370-\u039F\u03A1\u03A2\u03A4-\u03FF] [A-Za-z0-9\u0370-\u039F\u03A1\u03A2\u03A4-\u03FF]* ;     // variablesWrittenLikeThis: no `_` in names; Greek letters are names (η, λ, σ) except Σ and Π, which are the sum and product signs
fragment DIGITS : [0-9]+ ;
fragment EXP    : [eE] [+\-]? DIGITS ;
NL     : ('\r'? '\n')+ ;
COMMENT: ('#' | '//' | '%') ~[\r\n]* -> skip ;
WS     : [ \t]+ -> skip ;
LINECONT : '\\\\' [ \t]* ('\r'? '\n') -> skip ;
EOF_DUMMY : '\u0000' -> skip ;
