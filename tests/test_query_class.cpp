// test_query_class.cpp (Catch2) - the structure class the decision sees (routes::query_class_of, from the compiled equation's label masks) agrees with the family the workload generator
// (python/logds/AGREE/data_gen/gen_workloads.py) gives the same equation. A class that differs makes the query use another class's size threshold and gateway than the table it was measured in.
#include <catch2/catch_test_macros.hpp>
#include <string_view>
#include <utility>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
using namespace logds::AGREE;

namespace {
using logds::AGREE::coo::routes::experts::QClass;
QClass class_of(std::string_view eq) {
    const coo::Equation* E = coo::compile_equation(std::string(eq));
    REQUIRE((E && E->valid));
    return coo::routes::query_class_of(*E);
}
}  // namespace

TEST_CASE("query class of the generator's equations", "[query_class]") {
    // family batched: A[b..,p,q] B[b..,q,z] -> [b..,p,z]; rank 2 has no batch label (a plain matmul, a rectangular SpMM)
    for (const char* eq : {"pq,qz->pz", "ij,jk->ik", "bij,bjk->bik", "abij,abjk->abik", "bi,ij->bj", "abcdij,abcdjk->abcdik"}) CHECK(class_of(eq) == QClass::Batched);
    // chain3: A[a..,k] P1[k,y] P2[y,z] -> [a..,z]
    for (const char* eq : {"bi,ia,ac->bc", "abk,ky,yz->abz", "abck,ky,yz->abcz"}) CHECK(class_of(eq) == QClass::Chain3);
    // star: X1[s,e..,a] X2[s,e..,b] X3[s,e..,c] -> s
    for (const char* eq : {"sa,sb,sc->s", "sea,seb,sec->s", "sefa,sefb,sefc->s"}) CHECK(class_of(eq) == QClass::Star);
    // triangle: A[i,j,e..] B[j,k,e..] C[k,i,e..] -> scalar
    for (const char* eq : {"ij,jk,ki->", "ije,jke,kie->", "ijef,jkef,kief->"}) CHECK(class_of(eq) == QClass::Triangle);
    // outer2: A[a..] B[c..] -> [a..,c..]
    for (const char* eq : {"a,c->ac", "ab,cd->abcd", "abc,def->abcdef"}) CHECK(class_of(eq) == QClass::Outer);
}

TEST_CASE("query class: queries outside the families stay Other", "[query_class]") {
    for (const char* eq : {"i,i->", "ij,ij->", "ij,ij->ij", "ij,j->i", "i,ij->j", "ijk->i", "ij,jk,kl,lm->im"}) {
        INFO(eq);
        const QClass c = class_of(eq);
        if (std::string_view(eq) == "ij,ij->ij") CHECK(c == QClass::Batched);   // shared labels all kept in the output: the existing batched rule (unchanged)
        else CHECK(c == QClass::Other);
    }
}
