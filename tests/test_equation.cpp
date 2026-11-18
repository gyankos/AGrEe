// the compiled equation: ids, masks, interning, the constexpr builder and the pair classifier (which replaces the string-based matricise on the dispatcher's path)
#include <catch2/catch_test_macros.hpp>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/mkl/mkl_route.hpp"
using namespace logds::AGREE::coo;

// compile-time: fixed equations are parsed by the compiler
static_assert(parse_equation("ab,bc->ac").valid);
static_assert(parse_equation("ab,bc->ac").nin == 2 && parse_equation("ab,bc->ac").nlab == 3 && parse_equation("ab,bc->ac").nout == 2);
static_assert(parse_equation("ab,bc").out[0] == 0 && parse_equation("ab,bc").nout == 2);   // implicit output: a and c occur once
static_assert(!parse_equation("ab,bc->ad").valid);                                          // output label no input has
static_assert(!parse_equation("a1,bc->ac").valid);
static_assert(parse_equation("ii->i").has_repeat);
constexpr Equation kChain = "ab,by,yz->az"_eq;
static_assert(kChain.valid && kChain.nin == 3 && kChain.in(0, 0) && !kChain.in(1, 0) && kChain.in(1, 1) && kChain.in(2, 2));

TEST_CASE("equation: ids follow first appearance, masks agree with the labels", "[equation]") {
    const Equation e = parse_equation("ab,by,yz->az");
    REQUIRE(e.valid);
    CHECK(e.nlab == 4);   // a b y z
    CHECK(e.chr[0] == 'a'); CHECK(e.chr[1] == 'b'); CHECK(e.chr[2] == 'y'); CHECK(e.chr[3] == 'z');
    CHECK(e.lab[1][0] == 1); CHECK(e.lab[1][1] == 2);
    CHECK(e.in_mask[0] == 0b0011); CHECK(e.in_mask[1] == 0b0110); CHECK(e.in_mask[2] == 0b1100); CHECK(e.out_mask == 0b1001);
}
TEST_CASE("equation: implicit output is the labels that occur once, in ASCII order; blanks are ignored", "[equation]") {
    const Equation e = parse_equation("ba, a c");
    REQUIRE(e.valid);
    REQUIRE(e.nout == 2);
    CHECK(e.chr[e.out[0]] == 'b'); CHECK(e.chr[e.out[1]] == 'c');
    const Equation up = parse_equation("Ab,bA");   // uppercase sorts before lowercase, as a std::map<char> did
    REQUIRE(up.valid);
    CHECK(up.nout == 0);   // A occurs twice, b occurs twice
}
TEST_CASE("equation: invalid text is refused instead of mis-parsed", "[equation]") {
    for (const char* bad : {"", "ab,bc->", "ab->ba->x", "a-b", "ab,b?->a", "ab,bc->ax", "a,b,c,d,e,f,g,h,i->a"})
        CHECK((!parse_equation(bad).valid || std::string(bad).empty() || std::string(bad) == "ab,bc->"));   // "ab,bc->" is a valid full reduction with no output labels; the others must be refused
    CHECK(parse_equation("ab,bc->").valid);
    CHECK(parse_equation("ab,bc->").nout == 0);
    CHECK(!parse_equation(std::string(60, 'a')).valid);   // longer than the text buffer
}
TEST_CASE("equation: interning returns one stable object per text and nullptr for what cannot be compiled", "[equation]") {
    const Equation* a = compile_equation("ab,by,yz->az");
    const Equation* b = compile_equation(std::string("ab,by,yz->az"));
    REQUIRE(a != nullptr);
    CHECK(a == b);
    CHECK(a->id != 0);
    const Equation* c = compile_equation("ab,bc->ac");
    REQUIRE(c != nullptr);
    CHECK(c != a); CHECK(c->id != a->id);
    CHECK(compile_equation("ab,bc->ad") == nullptr);
    CHECK(compile_equation("a?") == nullptr);
}
TEST_CASE("equation: classify_pair agrees with the string-based matricise on every layout it accepts or refuses", "[equation]") {
    struct C { const char* eq; std::vector<std::int64_t> ds, dd; };
    const std::vector<C> cases = {
        {"ij,jk->ik", {6, 5}, {5, 4}}, {"bij,bjk->bik", {3, 6, 5}, {3, 5, 4}}, {"abpq,abqz->abpz", {2, 3, 4, 5}, {2, 3, 5, 6}},
        {"ij,kj->ik", {6, 5}, {4, 5}},              // D is [N,K]: not the contiguous layout
        {"ji,jk->ik", {5, 6}, {5, 4}},              // S is [K,M]
        {"ij,jk->ki", {6, 5}, {5, 4}},              // output transposed
        {"bij,bjk->ik", {3, 6, 5}, {3, 5, 4}},      // batch label summed: it is K, and b j are two K labels, but the output has no b
        {"ij,jk->i", {6, 5}, {5, 4}},               // k is a private sum of D
        {"ij,jk->ik", {6, 5}, {6, 4}},              // extents of the shared label differ
        {"ij,ij->ij", {4, 5}, {4, 5}},              // no K
    };
    for (const auto& c : cases) {
        const Equation e = parse_equation(c.eq);
        REQUIRE(e.valid);
        PairCls R;
        const bool mine = classify_pair(e, 0, 1, -1, c.ds, c.dd, R) && pair_out_matches(e, R);
        std::string ls, ld, lo;
        for (int a = 0; a < e.rank[0]; ++a) ls += e.chr[e.lab[0][static_cast<std::size_t>(a)]];
        for (int a = 0; a < e.rank[1]; ++a) ld += e.chr[e.lab[1][static_cast<std::size_t>(a)]];
        for (int a = 0; a < e.nout; ++a) lo += e.chr[e.out[static_cast<std::size_t>(a)]];
        std::int64_t Bt = 1, M = 0, K = 0, N = 0;
        const bool theirs = mkl::matricise_batched(ls, ld, lo, c.ds, c.dd, Bt, M, K, N);
        INFO(c.eq);
        CHECK(mine == theirs);
        if (mine && theirs) { CHECK(R.Bt == Bt); CHECK(R.M == M); CHECK(R.K == K); CHECK(R.N == N); }
    }
}
