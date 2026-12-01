// The compiled Equation is canonical: letters are only a spelling. Same structure <=> same skey / same_structure / same interned cid, whatever the letters; the text id still tells spellings apart.
#include <catch2/catch_test_macros.hpp>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation_ids.hpp"
using namespace logds::AGREE::coo;

// at build time: renaming the letters changes nothing, a different structure changes the key
static_assert(same_structure(parse_equation("ab,bc->ac"), parse_equation("ij,jk->ik")));
static_assert(parse_equation("ab,bc->ac").skey == parse_equation("xz,zq->xq").skey && parse_equation("ab,bc->ac").skey != 0);
static_assert(!same_structure(parse_equation("ab,bc->ac"), parse_equation("ab,bc->ca")));      // another output order
static_assert(!same_structure(parse_equation("ab,bc->ac"), parse_equation("ab,cb->ac")));      // another operand layout
static_assert(!same_structure(parse_equation("ab,bc->ac"), parse_equation("ab,bc,cd->ad")));   // another arity
static_assert(same_structure(parse_equation("ba,ac"), parse_equation("ab,bc")));               // implicit output resolved to ids: here it coincides ...
static_assert(!same_structure(parse_equation("ca,ab"), parse_equation("ab,bc")));              // ... and here ASCII order of the letters puts the output the other way round: another structure

TEST_CASE("compiled equations: canonical id is shared by every renaming, the text id is not", "[equation][canon]") {
    const Equation* a = compile_equation("ab,bc->ac"); const Equation* b = compile_equation("ij,jk->ik"); const Equation* c = compile_equation("ab,bc->ca");
    REQUIRE(a); REQUIRE(b); REQUIRE(c);
    CHECK(a->cid != 0); CHECK(a->cid == b->cid); CHECK(a->cid != c->cid);
    CHECK(a->id != b->id);                       // the spelling is still told apart
    CHECK(a->skey == b->skey); CHECK(a->skey != c->skey);
    CHECK(compile_equation("ab,bc->ac") == a);   // interning by text is unchanged
    // a derived (non-interned) equation has the key but no ids; interning it gives the canonical id of its structure
    Equation d = parse_equation("pq,qr->pr"); CHECK(d.cid == 0); CHECK(d.skey == a->skey);
    const Equation* e = intern_equation(d); REQUIRE(e); CHECK(e->cid == a->cid);
    // several operands and implicit outputs
    const Equation* s1 = compile_equation("sbx,sby->s"); const Equation* s2 = compile_equation("abc,abd->a"); REQUIRE(s1); REQUIRE(s2); CHECK(s1->cid == s2->cid);
}

TEST_CASE("declared equations: the canonical id is the enumerator, other structures get an id above the enum", "[equation][canon][eqid]") {
    CHECK(compile_equation("ij,jk->ik")->cid == static_cast<std::uint32_t>(EqId::Matmul));
    CHECK(eq_id(*compile_equation("pq,qr->pr")) == EqId::Matmul);
    CHECK(eq_id(*compile_equation("sbx,sby->s")) == EqId::Star2);
    CHECK(eq_id(*compile_equation("ij,jk,kl,lm->im")) == EqId::Chain4);
    CHECK(eq_id(parse_equation("xy,yz,zw->xw")) == EqId::Chain3);   // not interned (cid 0): found by its structural key
    const Equation* o = compile_equation("ab,bc,cd,de,ef->af"); CHECK(o->cid > kEqDeclared); CHECK(eq_id(*o) == EqId::Other);
    CHECK(compile_equation("uv,vw,wx,xy,yz->uz")->cid == o->cid);      // the undeclared structure is shared too
    CHECK(eq_name(EqId::Triangle) == "Triangle");
    for (std::uint32_t i = 1; i <= kEqDeclared; ++i) { const Equation* e = compile_equation(std::string_view(eq_of(static_cast<EqId>(i)).text.data(), eq_of(static_cast<EqId>(i)).text_len)); REQUIRE(e); CHECK(e->cid == i); }
}

TEST_CASE("QClass: the table of the declared equations agrees with the rule, for every spelling", "[equation][canon][qclass]") {
    namespace ex = logds::AGREE::coo::routes::experts;
    for (std::uint32_t i = 1; i <= kEqDeclared; ++i) { const Equation e = eq_of(static_cast<EqId>(i)); CHECK(kEqClass[i - 1] == ex::query_class_rule(e)); }
    CHECK(eq_class(*compile_equation("ij,jk->ik")) == ex::QClass::Batched);   // matmul is Batched (the class of the 2-operand contraction with a private label on each side)
    CHECK(eq_class(*compile_equation("sbx,sby->s")) == ex::query_class_rule(*compile_equation("sbx,sby->s")));
    CHECK(eq_class(*compile_equation("ab,bc,cd,de,ef->af")) == ex::QClass::Other);   // undeclared: the rule
    CHECK(eq_class(*compile_equation("ab,bc,ca->")) == ex::QClass::Triangle);
}
