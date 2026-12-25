

#include "AGrEeListener.h"
#include "AGrEeVisitor.h"

#include "AGrEeParser.h"


using namespace antlrcpp;
using namespace logds::AGREE::lang;

using namespace antlr4;

namespace {

struct AGrEeParserStaticData final {
  AGrEeParserStaticData(std::vector<std::string> ruleNames,
                        std::vector<std::string> literalNames,
                        std::vector<std::string> symbolicNames)
      : ruleNames(std::move(ruleNames)), literalNames(std::move(literalNames)),
        symbolicNames(std::move(symbolicNames)),
        vocabulary(this->literalNames, this->symbolicNames) {}

  AGrEeParserStaticData(const AGrEeParserStaticData&) = delete;
  AGrEeParserStaticData(AGrEeParserStaticData&&) = delete;
  AGrEeParserStaticData& operator=(const AGrEeParserStaticData&) = delete;
  AGrEeParserStaticData& operator=(AGrEeParserStaticData&&) = delete;

  std::vector<antlr4::dfa::DFA> decisionToDFA;
  antlr4::atn::PredictionContextCache sharedContextCache;
  const std::vector<std::string> ruleNames;
  const std::vector<std::string> literalNames;
  const std::vector<std::string> symbolicNames;
  const antlr4::dfa::Vocabulary vocabulary;
  antlr4::atn::SerializedATNView serializedATN;
  std::unique_ptr<antlr4::atn::ATN> atn;
};

::antlr4::internal::OnceFlag agreeParserOnceFlag;
#if ANTLR4_USE_THREAD_LOCAL_CACHE
static thread_local
#endif
std::unique_ptr<AGrEeParserStaticData> agreeParserStaticData = nullptr;

void agreeParserInitialize() {
#if ANTLR4_USE_THREAD_LOCAL_CACHE
  if (agreeParserStaticData != nullptr) {
    return;
  }
#else
  assert(agreeParserStaticData == nullptr);
#endif
  auto staticData = std::make_unique<AGrEeParserStaticData>(
    std::vector<std::string>{
      "program", "inSec", "parSec", "statesSec", "tensorDecl", "parDecl", 
      "shape", "dim", "body", "statement", "assignment", "lhs", "loop", 
      "expr", "implExpr", "orExpr", "andExpr", "cmpExpr", "addExpr", "mulExpr", 
      "prodExpr", "unaryExpr", "reducer", "axes", "axis", "powExpr", "powArg", 
      "postfix", "indexList", "indexItem", "sliceSpec", "atom", "fn", "callArgs", 
      "exprList", "paramList", "param", "paramValue", "cmpOp", "sub", "signedNum", 
      "number", "outSec", "outItem", "tensorList", "optParams", "optParam", 
      "trainingSec", "gradClip", "gradValue", "trackSec", "ident"
    },
    std::vector<std::string>{
      "", "':'", "';'", "'['", "','", "']'", "'@'", "'_'", "'{'", "'}'", 
      "'^'", "'('", "')'", "'='", "'program'", "'in'", "'par'", "'states'", 
      "'out'", "'track'", "'static'", "'sequence'", "'grad'", "'zero'", 
      "'rand'", "'fixpoint'", "'recurrent'", "'warm-start'", "'loop'", "'end'", 
      "'training'", "'if'", "'then'", "'else'", "'dense'", "'coo'", "'stream'", 
      "'int'", "'float'", "'true'", "'false'", "'max'", "'min'", "'with'", 
      "'seed'", "'scale'", "'gradless'", "'tol'", "'for'", "'steps'", "'do'", 
      "'throw'", "'logging'", "'every'", "'norm'", "'clip'", "'contribution'", 
      "'node'", "'off'", "'inf'", "", "", "", "", "", "", "", "", "", "", 
      "", "", "", "", "'/'", "'+'", "'-'", "", "", "", "", "", "'\\u00B2'", 
      "", "", "", "", "", "'>'", "'<'", "", "", "", "", "", "", "", "", 
      "", "'\\u0000'"
    },
    std::vector<std::string>{
      "", "", "", "", "", "", "", "", "", "", "", "", "", "", "PROGRAM", 
      "IN", "PAR", "STATES", "OUT", "TRACK", "STATIC", "SEQUENCE", "GRAD", 
      "ZERO", "RAND", "FIXPOINT", "RECURRENT", "WARM_START", "LOOP", "END", 
      "TRAINING", "IF", "THEN", "ELSE", "DENSE", "COO", "STREAM", "INT_T", 
      "FLOAT_T", "TRUE", "FALSE", "MAX", "MIN", "WITH", "SEED", "SCALE", 
      "GRADLESS", "TOL", "FOR", "STEPS", "DO", "THROW", "LOGGING", "EVERY", 
      "NORM", "CLIP", "CONTRIBUTION", "NODE", "OFF", "INF", "SUM", "PROD", 
      "FORALL", "EXISTS", "AND", "OR", "NOT", "IMPL", "TAND", "TOR", "LAND", 
      "LOR", "ODOT", "CDOT", "DIV", "PLUS", "MINUS", "SQRT", "LN", "LOG2", 
      "LOG10", "TANH", "SUP2", "BAR", "GE", "LE", "NE", "EQ", "GT", "LT", 
      "ASSIGN", "STRING", "FLOAT", "INT", "ID", "NL", "COMMENT", "WS", "LINECONT", 
      "EOF_DUMMY"
    }
  );
  static const int32_t serializedATNSegment[] = {
  	4,1,99,848,2,0,7,0,2,1,7,1,2,2,7,2,2,3,7,3,2,4,7,4,2,5,7,5,2,6,7,6,2,
  	7,7,7,2,8,7,8,2,9,7,9,2,10,7,10,2,11,7,11,2,12,7,12,2,13,7,13,2,14,7,
  	14,2,15,7,15,2,16,7,16,2,17,7,17,2,18,7,18,2,19,7,19,2,20,7,20,2,21,7,
  	21,2,22,7,22,2,23,7,23,2,24,7,24,2,25,7,25,2,26,7,26,2,27,7,27,2,28,7,
  	28,2,29,7,29,2,30,7,30,2,31,7,31,2,32,7,32,2,33,7,33,2,34,7,34,2,35,7,
  	35,2,36,7,36,2,37,7,37,2,38,7,38,2,39,7,39,2,40,7,40,2,41,7,41,2,42,7,
  	42,2,43,7,43,2,44,7,44,2,45,7,45,2,46,7,46,2,47,7,47,2,48,7,48,2,49,7,
  	49,2,50,7,50,2,51,7,51,1,0,5,0,106,8,0,10,0,12,0,109,9,0,1,0,1,0,1,0,
  	1,0,4,0,115,8,0,11,0,12,0,116,1,0,3,0,120,8,0,1,0,3,0,123,8,0,1,0,3,0,
  	126,8,0,1,0,1,0,3,0,130,8,0,1,0,3,0,133,8,0,1,0,1,0,1,1,1,1,1,1,5,1,140,
  	8,1,10,1,12,1,143,9,1,1,1,4,1,146,8,1,11,1,12,1,147,1,1,1,1,5,1,152,8,
  	1,10,1,12,1,155,9,1,1,2,1,2,1,2,5,2,160,8,2,10,2,12,2,163,9,2,1,2,4,2,
  	166,8,2,11,2,12,2,167,1,2,1,2,5,2,172,8,2,10,2,12,2,175,9,2,1,3,1,3,1,
  	3,5,3,180,8,3,10,3,12,3,183,9,3,1,3,4,3,186,8,3,11,3,12,3,187,1,3,1,3,
  	5,3,192,8,3,10,3,12,3,195,9,3,1,4,1,4,3,4,199,8,4,1,4,3,4,202,8,4,1,4,
  	1,4,1,4,5,4,207,8,4,10,4,12,4,210,9,4,1,5,1,5,1,5,1,5,1,5,3,5,217,8,5,
  	1,5,1,5,3,5,221,8,5,3,5,223,8,5,1,5,3,5,226,8,5,1,5,1,5,1,5,5,5,231,8,
  	5,10,5,12,5,234,9,5,1,6,1,6,1,6,1,6,5,6,240,8,6,10,6,12,6,243,9,6,1,6,
  	1,6,1,6,1,6,3,6,249,8,6,1,7,1,7,3,7,253,8,7,1,8,1,8,5,8,257,8,8,10,8,
  	12,8,260,9,8,1,9,1,9,4,9,264,8,9,11,9,12,9,265,1,9,1,9,4,9,270,8,9,11,
  	9,12,9,271,1,9,3,9,275,8,9,1,10,1,10,1,10,5,10,280,8,10,10,10,12,10,283,
  	9,10,1,10,1,10,1,11,1,11,1,11,1,11,1,11,5,11,292,8,11,10,11,12,11,295,
  	9,11,1,12,1,12,3,12,299,8,12,1,12,1,12,1,12,3,12,304,8,12,1,12,1,12,1,
  	12,3,12,309,8,12,1,12,1,12,3,12,313,8,12,1,12,4,12,316,8,12,11,12,12,
  	12,317,1,12,1,12,1,12,1,12,1,12,1,12,1,12,1,12,3,12,328,8,12,1,12,5,12,
  	331,8,12,10,12,12,12,334,9,12,1,13,1,13,1,13,1,13,1,13,1,13,1,13,1,13,
  	3,13,344,8,13,1,14,1,14,1,14,3,14,349,8,14,1,14,5,14,352,8,14,10,14,12,
  	14,355,9,14,1,14,3,14,358,8,14,1,15,1,15,1,15,3,15,363,8,15,1,15,5,15,
  	366,8,15,10,15,12,15,369,9,15,1,15,5,15,372,8,15,10,15,12,15,375,9,15,
  	1,16,1,16,1,16,3,16,380,8,16,1,16,5,16,383,8,16,10,16,12,16,386,9,16,
  	1,16,5,16,389,8,16,10,16,12,16,392,9,16,1,17,1,17,1,17,3,17,397,8,17,
  	1,17,1,17,3,17,401,8,17,1,18,1,18,1,18,5,18,406,8,18,10,18,12,18,409,
  	9,18,1,18,5,18,412,8,18,10,18,12,18,415,9,18,1,19,1,19,1,19,5,19,420,
  	8,19,10,19,12,19,423,9,19,1,19,5,19,426,8,19,10,19,12,19,429,9,19,1,20,
  	4,20,432,8,20,11,20,12,20,433,1,21,1,21,1,21,1,21,1,21,1,21,3,21,442,
  	8,21,1,21,1,21,1,21,3,21,447,8,21,1,22,1,22,1,23,1,23,1,23,1,23,1,23,
  	1,23,1,23,5,23,458,8,23,10,23,12,23,461,9,23,1,23,1,23,3,23,465,8,23,
  	1,24,1,24,3,24,469,8,24,1,25,1,25,1,25,1,25,3,25,475,8,25,1,26,1,26,1,
  	26,1,26,1,26,1,26,1,26,3,26,484,8,26,1,27,1,27,1,27,1,27,1,27,5,27,491,
  	8,27,10,27,12,27,494,9,27,1,28,1,28,1,28,5,28,499,8,28,10,28,12,28,502,
  	9,28,1,28,1,28,3,28,506,8,28,1,29,1,29,1,29,3,29,511,8,29,1,29,3,29,514,
  	8,29,1,30,3,30,517,8,30,1,30,1,30,3,30,521,8,30,1,31,1,31,1,31,1,31,5,
  	31,527,8,31,10,31,12,31,530,9,31,1,31,3,31,533,8,31,1,31,5,31,536,8,31,
  	10,31,12,31,539,9,31,1,31,1,31,1,31,1,31,1,31,1,31,1,31,1,31,1,31,1,31,
  	1,31,1,31,1,31,1,31,1,31,5,31,556,8,31,10,31,12,31,559,9,31,1,31,1,31,
  	5,31,563,8,31,10,31,12,31,566,9,31,1,31,1,31,1,31,1,31,5,31,572,8,31,
  	10,31,12,31,575,9,31,1,31,1,31,5,31,579,8,31,10,31,12,31,582,9,31,1,31,
  	1,31,1,31,1,31,1,31,1,31,1,31,1,31,1,31,1,31,1,31,1,31,1,31,1,31,3,31,
  	598,8,31,1,32,1,32,1,33,1,33,1,33,3,33,605,8,33,3,33,607,8,33,1,33,1,
  	33,3,33,611,8,33,3,33,613,8,33,1,34,1,34,1,34,5,34,618,8,34,10,34,12,
  	34,621,9,34,1,34,5,34,624,8,34,10,34,12,34,627,9,34,1,35,1,35,1,35,5,
  	35,632,8,35,10,35,12,35,635,9,35,1,35,5,35,638,8,35,10,35,12,35,641,9,
  	35,1,36,1,36,1,36,1,36,1,37,1,37,1,37,1,37,1,37,1,37,1,37,1,37,1,37,5,
  	37,656,8,37,10,37,12,37,659,9,37,3,37,661,8,37,1,37,1,37,3,37,665,8,37,
  	1,38,1,38,1,39,1,39,1,39,1,39,1,39,1,39,3,39,675,8,39,1,39,1,39,3,39,
  	679,8,39,1,40,3,40,682,8,40,1,40,1,40,1,41,1,41,1,42,1,42,1,42,5,42,691,
  	8,42,10,42,12,42,694,9,42,1,42,4,42,697,8,42,11,42,12,42,698,1,43,3,43,
  	702,8,43,1,43,1,43,1,43,5,43,707,8,43,10,43,12,43,710,9,43,1,43,1,43,
  	5,43,714,8,43,10,43,12,43,717,9,43,1,43,1,43,3,43,721,8,43,1,43,5,43,
  	724,8,43,10,43,12,43,727,9,43,1,43,1,43,5,43,731,8,43,10,43,12,43,734,
  	9,43,3,43,736,8,43,1,44,1,44,1,44,5,44,741,8,44,10,44,12,44,744,9,44,
  	1,44,5,44,747,8,44,10,44,12,44,750,9,44,1,45,1,45,5,45,754,8,45,10,45,
  	12,45,757,9,45,1,45,1,45,1,45,5,45,762,8,45,10,45,12,45,765,9,45,1,45,
  	5,45,768,8,45,10,45,12,45,771,9,45,3,45,773,8,45,1,45,5,45,776,8,45,10,
  	45,12,45,779,9,45,1,45,1,45,1,46,1,46,1,46,1,46,1,47,1,47,1,47,1,47,3,
  	47,791,8,47,1,47,1,47,1,47,1,47,3,47,797,8,47,1,47,1,47,1,47,3,47,802,
  	8,47,1,47,3,47,805,8,47,1,47,5,47,808,8,47,10,47,12,47,811,9,47,1,47,
  	3,47,814,8,47,1,48,1,48,1,48,1,48,3,48,820,8,48,1,48,1,48,3,48,824,8,
  	48,1,48,5,48,827,8,48,10,48,12,48,830,9,48,1,49,1,49,1,49,3,49,835,8,
  	49,1,50,1,50,1,50,1,50,5,50,841,8,50,10,50,12,50,844,9,50,1,51,1,51,1,
  	51,0,0,52,0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42,
  	44,46,48,50,52,54,56,58,60,62,64,66,68,70,72,74,76,78,80,82,84,86,88,
  	90,92,94,96,98,100,102,0,11,1,0,25,26,3,0,65,65,69,69,71,71,3,0,64,64,
  	68,68,70,70,1,0,75,76,1,0,72,74,2,0,41,42,60,63,1,0,78,81,1,0,84,89,1,
  	0,92,93,1,0,34,36,2,0,43,59,94,94,938,0,107,1,0,0,0,2,136,1,0,0,0,4,156,
  	1,0,0,0,6,176,1,0,0,0,8,201,1,0,0,0,10,222,1,0,0,0,12,248,1,0,0,0,14,
  	252,1,0,0,0,16,258,1,0,0,0,18,274,1,0,0,0,20,276,1,0,0,0,22,286,1,0,0,
  	0,24,296,1,0,0,0,26,343,1,0,0,0,28,345,1,0,0,0,30,359,1,0,0,0,32,376,
  	1,0,0,0,34,393,1,0,0,0,36,402,1,0,0,0,38,416,1,0,0,0,40,431,1,0,0,0,42,
  	446,1,0,0,0,44,448,1,0,0,0,46,450,1,0,0,0,48,468,1,0,0,0,50,470,1,0,0,
  	0,52,483,1,0,0,0,54,485,1,0,0,0,56,495,1,0,0,0,58,513,1,0,0,0,60,516,
  	1,0,0,0,62,597,1,0,0,0,64,599,1,0,0,0,66,612,1,0,0,0,68,614,1,0,0,0,70,
  	628,1,0,0,0,72,642,1,0,0,0,74,664,1,0,0,0,76,666,1,0,0,0,78,668,1,0,0,
  	0,80,681,1,0,0,0,82,685,1,0,0,0,84,687,1,0,0,0,86,735,1,0,0,0,88,737,
  	1,0,0,0,90,751,1,0,0,0,92,782,1,0,0,0,94,786,1,0,0,0,96,815,1,0,0,0,98,
  	834,1,0,0,0,100,836,1,0,0,0,102,845,1,0,0,0,104,106,5,95,0,0,105,104,
  	1,0,0,0,106,109,1,0,0,0,107,105,1,0,0,0,107,108,1,0,0,0,108,110,1,0,0,
  	0,109,107,1,0,0,0,110,111,5,14,0,0,111,112,3,102,51,0,112,114,5,1,0,0,
  	113,115,5,95,0,0,114,113,1,0,0,0,115,116,1,0,0,0,116,114,1,0,0,0,116,
  	117,1,0,0,0,117,119,1,0,0,0,118,120,3,2,1,0,119,118,1,0,0,0,119,120,1,
  	0,0,0,120,122,1,0,0,0,121,123,3,4,2,0,122,121,1,0,0,0,122,123,1,0,0,0,
  	123,125,1,0,0,0,124,126,3,6,3,0,125,124,1,0,0,0,125,126,1,0,0,0,126,127,
  	1,0,0,0,127,129,3,16,8,0,128,130,3,84,42,0,129,128,1,0,0,0,129,130,1,
  	0,0,0,130,132,1,0,0,0,131,133,3,94,47,0,132,131,1,0,0,0,132,133,1,0,0,
  	0,133,134,1,0,0,0,134,135,5,0,0,1,135,1,1,0,0,0,136,137,5,15,0,0,137,
  	141,5,1,0,0,138,140,5,95,0,0,139,138,1,0,0,0,140,143,1,0,0,0,141,139,
  	1,0,0,0,141,142,1,0,0,0,142,145,1,0,0,0,143,141,1,0,0,0,144,146,3,8,4,
  	0,145,144,1,0,0,0,146,147,1,0,0,0,147,145,1,0,0,0,147,148,1,0,0,0,148,
  	149,1,0,0,0,149,153,5,2,0,0,150,152,5,95,0,0,151,150,1,0,0,0,152,155,
  	1,0,0,0,153,151,1,0,0,0,153,154,1,0,0,0,154,3,1,0,0,0,155,153,1,0,0,0,
  	156,157,5,16,0,0,157,161,5,1,0,0,158,160,5,95,0,0,159,158,1,0,0,0,160,
  	163,1,0,0,0,161,159,1,0,0,0,161,162,1,0,0,0,162,165,1,0,0,0,163,161,1,
  	0,0,0,164,166,3,10,5,0,165,164,1,0,0,0,166,167,1,0,0,0,167,165,1,0,0,
  	0,167,168,1,0,0,0,168,169,1,0,0,0,169,173,5,2,0,0,170,172,5,95,0,0,171,
  	170,1,0,0,0,172,175,1,0,0,0,173,171,1,0,0,0,173,174,1,0,0,0,174,5,1,0,
  	0,0,175,173,1,0,0,0,176,177,5,17,0,0,177,181,5,1,0,0,178,180,5,95,0,0,
  	179,178,1,0,0,0,180,183,1,0,0,0,181,179,1,0,0,0,181,182,1,0,0,0,182,185,
  	1,0,0,0,183,181,1,0,0,0,184,186,3,10,5,0,185,184,1,0,0,0,186,187,1,0,
  	0,0,187,185,1,0,0,0,187,188,1,0,0,0,188,189,1,0,0,0,189,193,5,2,0,0,190,
  	192,5,95,0,0,191,190,1,0,0,0,192,195,1,0,0,0,193,191,1,0,0,0,193,194,
  	1,0,0,0,194,7,1,0,0,0,195,193,1,0,0,0,196,202,5,20,0,0,197,199,5,22,0,
  	0,198,197,1,0,0,0,198,199,1,0,0,0,199,200,1,0,0,0,200,202,5,21,0,0,201,
  	196,1,0,0,0,201,198,1,0,0,0,202,203,1,0,0,0,203,204,3,102,51,0,204,208,
  	3,12,6,0,205,207,5,95,0,0,206,205,1,0,0,0,207,210,1,0,0,0,208,206,1,0,
  	0,0,208,209,1,0,0,0,209,9,1,0,0,0,210,208,1,0,0,0,211,223,5,23,0,0,212,
  	216,5,24,0,0,213,214,5,43,0,0,214,215,5,44,0,0,215,217,5,93,0,0,216,213,
  	1,0,0,0,216,217,1,0,0,0,217,220,1,0,0,0,218,219,5,45,0,0,219,221,3,82,
  	41,0,220,218,1,0,0,0,220,221,1,0,0,0,221,223,1,0,0,0,222,211,1,0,0,0,
  	222,212,1,0,0,0,223,225,1,0,0,0,224,226,5,46,0,0,225,224,1,0,0,0,225,
  	226,1,0,0,0,226,227,1,0,0,0,227,228,3,102,51,0,228,232,3,12,6,0,229,231,
  	5,95,0,0,230,229,1,0,0,0,231,234,1,0,0,0,232,230,1,0,0,0,232,233,1,0,
  	0,0,233,11,1,0,0,0,234,232,1,0,0,0,235,236,5,3,0,0,236,241,3,14,7,0,237,
  	238,5,4,0,0,238,240,3,14,7,0,239,237,1,0,0,0,240,243,1,0,0,0,241,239,
  	1,0,0,0,241,242,1,0,0,0,242,244,1,0,0,0,243,241,1,0,0,0,244,245,5,5,0,
  	0,245,249,1,0,0,0,246,249,5,37,0,0,247,249,5,38,0,0,248,235,1,0,0,0,248,
  	246,1,0,0,0,248,247,1,0,0,0,249,13,1,0,0,0,250,253,5,93,0,0,251,253,3,
  	102,51,0,252,250,1,0,0,0,252,251,1,0,0,0,253,15,1,0,0,0,254,257,3,18,
  	9,0,255,257,5,95,0,0,256,254,1,0,0,0,256,255,1,0,0,0,257,260,1,0,0,0,
  	258,256,1,0,0,0,258,259,1,0,0,0,259,17,1,0,0,0,260,258,1,0,0,0,261,263,
  	3,20,10,0,262,264,5,95,0,0,263,262,1,0,0,0,264,265,1,0,0,0,265,263,1,
  	0,0,0,265,266,1,0,0,0,266,275,1,0,0,0,267,269,3,26,13,0,268,270,5,95,
  	0,0,269,268,1,0,0,0,270,271,1,0,0,0,271,269,1,0,0,0,271,272,1,0,0,0,272,
  	275,1,0,0,0,273,275,3,24,12,0,274,261,1,0,0,0,274,267,1,0,0,0,274,273,
  	1,0,0,0,275,19,1,0,0,0,276,277,3,22,11,0,277,281,5,90,0,0,278,280,5,95,
  	0,0,279,278,1,0,0,0,280,283,1,0,0,0,281,279,1,0,0,0,281,282,1,0,0,0,282,
  	284,1,0,0,0,283,281,1,0,0,0,284,285,3,26,13,0,285,21,1,0,0,0,286,293,
  	3,102,51,0,287,288,5,3,0,0,288,289,3,56,28,0,289,290,5,5,0,0,290,292,
  	1,0,0,0,291,287,1,0,0,0,292,295,1,0,0,0,293,291,1,0,0,0,293,294,1,0,0,
  	0,294,23,1,0,0,0,295,293,1,0,0,0,296,298,7,0,0,0,297,299,5,27,0,0,298,
  	297,1,0,0,0,298,299,1,0,0,0,299,300,1,0,0,0,300,303,5,28,0,0,301,302,
  	5,47,0,0,302,304,3,82,41,0,303,301,1,0,0,0,303,304,1,0,0,0,304,308,1,
  	0,0,0,305,306,5,48,0,0,306,307,5,49,0,0,307,309,5,93,0,0,308,305,1,0,
  	0,0,308,309,1,0,0,0,309,312,1,0,0,0,310,311,5,50,0,0,311,313,5,49,0,0,
  	312,310,1,0,0,0,312,313,1,0,0,0,313,315,1,0,0,0,314,316,5,95,0,0,315,
  	314,1,0,0,0,316,317,1,0,0,0,317,315,1,0,0,0,317,318,1,0,0,0,318,319,1,
  	0,0,0,319,320,3,16,8,0,320,321,5,29,0,0,321,327,5,28,0,0,322,323,5,51,
  	0,0,323,324,5,6,0,0,324,325,3,102,51,0,325,326,3,102,51,0,326,328,1,0,
  	0,0,327,322,1,0,0,0,327,328,1,0,0,0,328,332,1,0,0,0,329,331,5,95,0,0,
  	330,329,1,0,0,0,331,334,1,0,0,0,332,330,1,0,0,0,332,333,1,0,0,0,333,25,
  	1,0,0,0,334,332,1,0,0,0,335,336,5,31,0,0,336,337,3,26,13,0,337,338,5,
  	32,0,0,338,339,3,26,13,0,339,340,5,33,0,0,340,341,3,26,13,0,341,344,1,
  	0,0,0,342,344,3,28,14,0,343,335,1,0,0,0,343,342,1,0,0,0,344,27,1,0,0,
  	0,345,357,3,30,15,0,346,348,5,67,0,0,347,349,3,78,39,0,348,347,1,0,0,
  	0,348,349,1,0,0,0,349,353,1,0,0,0,350,352,5,95,0,0,351,350,1,0,0,0,352,
  	355,1,0,0,0,353,351,1,0,0,0,353,354,1,0,0,0,354,356,1,0,0,0,355,353,1,
  	0,0,0,356,358,3,28,14,0,357,346,1,0,0,0,357,358,1,0,0,0,358,29,1,0,0,
  	0,359,373,3,32,16,0,360,362,7,1,0,0,361,363,3,78,39,0,362,361,1,0,0,0,
  	362,363,1,0,0,0,363,367,1,0,0,0,364,366,5,95,0,0,365,364,1,0,0,0,366,
  	369,1,0,0,0,367,365,1,0,0,0,367,368,1,0,0,0,368,370,1,0,0,0,369,367,1,
  	0,0,0,370,372,3,32,16,0,371,360,1,0,0,0,372,375,1,0,0,0,373,371,1,0,0,
  	0,373,374,1,0,0,0,374,31,1,0,0,0,375,373,1,0,0,0,376,390,3,34,17,0,377,
  	379,7,2,0,0,378,380,3,78,39,0,379,378,1,0,0,0,379,380,1,0,0,0,380,384,
  	1,0,0,0,381,383,5,95,0,0,382,381,1,0,0,0,383,386,1,0,0,0,384,382,1,0,
  	0,0,384,385,1,0,0,0,385,387,1,0,0,0,386,384,1,0,0,0,387,389,3,34,17,0,
  	388,377,1,0,0,0,389,392,1,0,0,0,390,388,1,0,0,0,390,391,1,0,0,0,391,33,
  	1,0,0,0,392,390,1,0,0,0,393,400,3,36,18,0,394,396,3,76,38,0,395,397,3,
  	78,39,0,396,395,1,0,0,0,396,397,1,0,0,0,397,398,1,0,0,0,398,399,3,36,
  	18,0,399,401,1,0,0,0,400,394,1,0,0,0,400,401,1,0,0,0,401,35,1,0,0,0,402,
  	413,3,38,19,0,403,407,7,3,0,0,404,406,5,95,0,0,405,404,1,0,0,0,406,409,
  	1,0,0,0,407,405,1,0,0,0,407,408,1,0,0,0,408,410,1,0,0,0,409,407,1,0,0,
  	0,410,412,3,38,19,0,411,403,1,0,0,0,412,415,1,0,0,0,413,411,1,0,0,0,413,
  	414,1,0,0,0,414,37,1,0,0,0,415,413,1,0,0,0,416,427,3,40,20,0,417,421,
  	7,4,0,0,418,420,5,95,0,0,419,418,1,0,0,0,420,423,1,0,0,0,421,419,1,0,
  	0,0,421,422,1,0,0,0,422,424,1,0,0,0,423,421,1,0,0,0,424,426,3,40,20,0,
  	425,417,1,0,0,0,426,429,1,0,0,0,427,425,1,0,0,0,427,428,1,0,0,0,428,39,
  	1,0,0,0,429,427,1,0,0,0,430,432,3,42,21,0,431,430,1,0,0,0,432,433,1,0,
  	0,0,433,431,1,0,0,0,433,434,1,0,0,0,434,41,1,0,0,0,435,436,5,76,0,0,436,
  	447,3,42,21,0,437,438,5,66,0,0,438,447,3,42,21,0,439,441,3,44,22,0,440,
  	442,3,46,23,0,441,440,1,0,0,0,441,442,1,0,0,0,442,443,1,0,0,0,443,444,
  	3,40,20,0,444,447,1,0,0,0,445,447,3,50,25,0,446,435,1,0,0,0,446,437,1,
  	0,0,0,446,439,1,0,0,0,446,445,1,0,0,0,447,43,1,0,0,0,448,449,7,5,0,0,
  	449,45,1,0,0,0,450,464,5,7,0,0,451,465,3,102,51,0,452,465,5,93,0,0,453,
  	454,5,8,0,0,454,459,3,48,24,0,455,456,5,4,0,0,456,458,3,48,24,0,457,455,
  	1,0,0,0,458,461,1,0,0,0,459,457,1,0,0,0,459,460,1,0,0,0,460,462,1,0,0,
  	0,461,459,1,0,0,0,462,463,5,9,0,0,463,465,1,0,0,0,464,451,1,0,0,0,464,
  	452,1,0,0,0,464,453,1,0,0,0,465,47,1,0,0,0,466,469,3,102,51,0,467,469,
  	5,93,0,0,468,466,1,0,0,0,468,467,1,0,0,0,469,49,1,0,0,0,470,474,3,54,
  	27,0,471,475,5,82,0,0,472,473,5,10,0,0,473,475,3,52,26,0,474,471,1,0,
  	0,0,474,472,1,0,0,0,474,475,1,0,0,0,475,51,1,0,0,0,476,484,5,93,0,0,477,
  	484,5,92,0,0,478,484,3,102,51,0,479,480,5,8,0,0,480,481,3,26,13,0,481,
  	482,5,9,0,0,482,484,1,0,0,0,483,476,1,0,0,0,483,477,1,0,0,0,483,478,1,
  	0,0,0,483,479,1,0,0,0,484,53,1,0,0,0,485,492,3,62,31,0,486,487,5,3,0,
  	0,487,488,3,56,28,0,488,489,5,5,0,0,489,491,1,0,0,0,490,486,1,0,0,0,491,
  	494,1,0,0,0,492,490,1,0,0,0,492,493,1,0,0,0,493,55,1,0,0,0,494,492,1,
  	0,0,0,495,500,3,58,29,0,496,497,5,4,0,0,497,499,3,58,29,0,498,496,1,0,
  	0,0,499,502,1,0,0,0,500,498,1,0,0,0,500,501,1,0,0,0,501,505,1,0,0,0,502,
  	500,1,0,0,0,503,504,5,2,0,0,504,506,3,60,30,0,505,503,1,0,0,0,505,506,
  	1,0,0,0,506,57,1,0,0,0,507,510,3,102,51,0,508,509,7,3,0,0,509,511,5,93,
  	0,0,510,508,1,0,0,0,510,511,1,0,0,0,511,514,1,0,0,0,512,514,5,93,0,0,
  	513,507,1,0,0,0,513,512,1,0,0,0,514,59,1,0,0,0,515,517,5,93,0,0,516,515,
  	1,0,0,0,516,517,1,0,0,0,517,518,1,0,0,0,518,520,5,1,0,0,519,521,5,93,
  	0,0,520,519,1,0,0,0,520,521,1,0,0,0,521,61,1,0,0,0,522,598,3,82,41,0,
  	523,524,3,102,51,0,524,528,5,11,0,0,525,527,5,95,0,0,526,525,1,0,0,0,
  	527,530,1,0,0,0,528,526,1,0,0,0,528,529,1,0,0,0,529,532,1,0,0,0,530,528,
  	1,0,0,0,531,533,3,66,33,0,532,531,1,0,0,0,532,533,1,0,0,0,533,537,1,0,
  	0,0,534,536,5,95,0,0,535,534,1,0,0,0,536,539,1,0,0,0,537,535,1,0,0,0,
  	537,538,1,0,0,0,538,540,1,0,0,0,539,537,1,0,0,0,540,541,5,12,0,0,541,
  	598,1,0,0,0,542,598,3,102,51,0,543,544,3,64,32,0,544,545,3,62,31,0,545,
  	598,1,0,0,0,546,547,5,77,0,0,547,598,3,62,31,0,548,549,5,77,0,0,549,550,
  	5,8,0,0,550,551,3,26,13,0,551,552,5,9,0,0,552,598,1,0,0,0,553,557,5,83,
  	0,0,554,556,5,95,0,0,555,554,1,0,0,0,556,559,1,0,0,0,557,555,1,0,0,0,
  	557,558,1,0,0,0,558,560,1,0,0,0,559,557,1,0,0,0,560,564,3,26,13,0,561,
  	563,5,95,0,0,562,561,1,0,0,0,563,566,1,0,0,0,564,562,1,0,0,0,564,565,
  	1,0,0,0,565,567,1,0,0,0,566,564,1,0,0,0,567,568,5,83,0,0,568,598,1,0,
  	0,0,569,573,5,11,0,0,570,572,5,95,0,0,571,570,1,0,0,0,572,575,1,0,0,0,
  	573,571,1,0,0,0,573,574,1,0,0,0,574,576,1,0,0,0,575,573,1,0,0,0,576,580,
  	3,26,13,0,577,579,5,95,0,0,578,577,1,0,0,0,579,582,1,0,0,0,580,578,1,
  	0,0,0,580,581,1,0,0,0,581,583,1,0,0,0,582,580,1,0,0,0,583,584,5,12,0,
  	0,584,598,1,0,0,0,585,586,5,3,0,0,586,587,3,26,13,0,587,588,5,5,0,0,588,
  	589,5,7,0,0,589,590,5,8,0,0,590,591,3,80,40,0,591,592,5,9,0,0,592,593,
  	5,10,0,0,593,594,5,8,0,0,594,595,3,80,40,0,595,596,5,9,0,0,596,598,1,
  	0,0,0,597,522,1,0,0,0,597,523,1,0,0,0,597,542,1,0,0,0,597,543,1,0,0,0,
  	597,546,1,0,0,0,597,548,1,0,0,0,597,553,1,0,0,0,597,569,1,0,0,0,597,585,
  	1,0,0,0,598,63,1,0,0,0,599,600,7,6,0,0,600,65,1,0,0,0,601,606,3,68,34,
  	0,602,604,5,2,0,0,603,605,3,70,35,0,604,603,1,0,0,0,604,605,1,0,0,0,605,
  	607,1,0,0,0,606,602,1,0,0,0,606,607,1,0,0,0,607,613,1,0,0,0,608,610,5,
  	2,0,0,609,611,3,70,35,0,610,609,1,0,0,0,610,611,1,0,0,0,611,613,1,0,0,
  	0,612,601,1,0,0,0,612,608,1,0,0,0,613,67,1,0,0,0,614,625,3,26,13,0,615,
  	619,5,4,0,0,616,618,5,95,0,0,617,616,1,0,0,0,618,621,1,0,0,0,619,617,
  	1,0,0,0,619,620,1,0,0,0,620,622,1,0,0,0,621,619,1,0,0,0,622,624,3,26,
  	13,0,623,615,1,0,0,0,624,627,1,0,0,0,625,623,1,0,0,0,625,626,1,0,0,0,
  	626,69,1,0,0,0,627,625,1,0,0,0,628,639,3,72,36,0,629,633,5,4,0,0,630,
  	632,5,95,0,0,631,630,1,0,0,0,632,635,1,0,0,0,633,631,1,0,0,0,633,634,
  	1,0,0,0,634,636,1,0,0,0,635,633,1,0,0,0,636,638,3,72,36,0,637,629,1,0,
  	0,0,638,641,1,0,0,0,639,637,1,0,0,0,639,640,1,0,0,0,640,71,1,0,0,0,641,
  	639,1,0,0,0,642,643,3,102,51,0,643,644,5,13,0,0,644,645,3,74,37,0,645,
  	73,1,0,0,0,646,665,3,80,40,0,647,665,5,91,0,0,648,665,3,102,51,0,649,
  	665,5,39,0,0,650,665,5,40,0,0,651,660,5,3,0,0,652,657,3,80,40,0,653,654,
  	5,4,0,0,654,656,3,80,40,0,655,653,1,0,0,0,656,659,1,0,0,0,657,655,1,0,
  	0,0,657,658,1,0,0,0,658,661,1,0,0,0,659,657,1,0,0,0,660,652,1,0,0,0,660,
  	661,1,0,0,0,661,662,1,0,0,0,662,665,5,5,0,0,663,665,3,76,38,0,664,646,
  	1,0,0,0,664,647,1,0,0,0,664,648,1,0,0,0,664,649,1,0,0,0,664,650,1,0,0,
  	0,664,651,1,0,0,0,664,663,1,0,0,0,665,75,1,0,0,0,666,667,7,7,0,0,667,
  	77,1,0,0,0,668,678,5,7,0,0,669,679,3,102,51,0,670,679,3,82,41,0,671,674,
  	5,8,0,0,672,675,3,102,51,0,673,675,3,82,41,0,674,672,1,0,0,0,674,673,
  	1,0,0,0,675,676,1,0,0,0,676,677,5,9,0,0,677,679,1,0,0,0,678,669,1,0,0,
  	0,678,670,1,0,0,0,678,671,1,0,0,0,679,79,1,0,0,0,680,682,5,76,0,0,681,
  	680,1,0,0,0,681,682,1,0,0,0,682,683,1,0,0,0,683,684,3,82,41,0,684,81,
  	1,0,0,0,685,686,7,8,0,0,686,83,1,0,0,0,687,688,5,18,0,0,688,692,5,1,0,
  	0,689,691,5,95,0,0,690,689,1,0,0,0,691,694,1,0,0,0,692,690,1,0,0,0,692,
  	693,1,0,0,0,693,696,1,0,0,0,694,692,1,0,0,0,695,697,3,86,43,0,696,695,
  	1,0,0,0,697,698,1,0,0,0,698,696,1,0,0,0,698,699,1,0,0,0,699,85,1,0,0,
  	0,700,702,7,9,0,0,701,700,1,0,0,0,701,702,1,0,0,0,702,703,1,0,0,0,703,
  	704,3,102,51,0,704,708,5,11,0,0,705,707,5,95,0,0,706,705,1,0,0,0,707,
  	710,1,0,0,0,708,706,1,0,0,0,708,709,1,0,0,0,709,711,1,0,0,0,710,708,1,
  	0,0,0,711,715,3,88,44,0,712,714,5,95,0,0,713,712,1,0,0,0,714,717,1,0,
  	0,0,715,713,1,0,0,0,715,716,1,0,0,0,716,718,1,0,0,0,717,715,1,0,0,0,718,
  	720,5,12,0,0,719,721,3,90,45,0,720,719,1,0,0,0,720,721,1,0,0,0,721,725,
  	1,0,0,0,722,724,5,95,0,0,723,722,1,0,0,0,724,727,1,0,0,0,725,723,1,0,
  	0,0,725,726,1,0,0,0,726,736,1,0,0,0,727,725,1,0,0,0,728,732,3,102,51,
  	0,729,731,5,95,0,0,730,729,1,0,0,0,731,734,1,0,0,0,732,730,1,0,0,0,732,
  	733,1,0,0,0,733,736,1,0,0,0,734,732,1,0,0,0,735,701,1,0,0,0,735,728,1,
  	0,0,0,736,87,1,0,0,0,737,748,3,102,51,0,738,742,5,4,0,0,739,741,5,95,
  	0,0,740,739,1,0,0,0,741,744,1,0,0,0,742,740,1,0,0,0,742,743,1,0,0,0,743,
  	745,1,0,0,0,744,742,1,0,0,0,745,747,3,102,51,0,746,738,1,0,0,0,747,750,
  	1,0,0,0,748,746,1,0,0,0,748,749,1,0,0,0,749,89,1,0,0,0,750,748,1,0,0,
  	0,751,755,5,8,0,0,752,754,5,95,0,0,753,752,1,0,0,0,754,757,1,0,0,0,755,
  	753,1,0,0,0,755,756,1,0,0,0,756,772,1,0,0,0,757,755,1,0,0,0,758,769,3,
  	92,46,0,759,763,5,4,0,0,760,762,5,95,0,0,761,760,1,0,0,0,762,765,1,0,
  	0,0,763,761,1,0,0,0,763,764,1,0,0,0,764,766,1,0,0,0,765,763,1,0,0,0,766,
  	768,3,92,46,0,767,759,1,0,0,0,768,771,1,0,0,0,769,767,1,0,0,0,769,770,
  	1,0,0,0,770,773,1,0,0,0,771,769,1,0,0,0,772,758,1,0,0,0,772,773,1,0,0,
  	0,773,777,1,0,0,0,774,776,5,95,0,0,775,774,1,0,0,0,776,779,1,0,0,0,777,
  	775,1,0,0,0,777,778,1,0,0,0,778,780,1,0,0,0,779,777,1,0,0,0,780,781,5,
  	9,0,0,781,91,1,0,0,0,782,783,3,102,51,0,783,784,5,13,0,0,784,785,3,80,
  	40,0,785,93,1,0,0,0,786,787,5,30,0,0,787,790,5,43,0,0,788,789,5,93,0,
  	0,789,791,5,49,0,0,790,788,1,0,0,0,790,791,1,0,0,0,791,796,1,0,0,0,792,
  	793,5,52,0,0,793,794,5,53,0,0,794,795,5,93,0,0,795,797,5,49,0,0,796,792,
  	1,0,0,0,796,797,1,0,0,0,797,801,1,0,0,0,798,799,5,41,0,0,799,800,5,54,
  	0,0,800,802,3,82,41,0,801,798,1,0,0,0,801,802,1,0,0,0,802,804,1,0,0,0,
  	803,805,3,96,48,0,804,803,1,0,0,0,804,805,1,0,0,0,805,809,1,0,0,0,806,
  	808,5,95,0,0,807,806,1,0,0,0,808,811,1,0,0,0,809,807,1,0,0,0,809,810,
  	1,0,0,0,810,813,1,0,0,0,811,809,1,0,0,0,812,814,3,100,50,0,813,812,1,
  	0,0,0,813,814,1,0,0,0,814,95,1,0,0,0,815,816,5,22,0,0,816,819,5,55,0,
  	0,817,818,5,56,0,0,818,820,3,98,49,0,819,817,1,0,0,0,819,820,1,0,0,0,
  	820,823,1,0,0,0,821,822,5,57,0,0,822,824,3,98,49,0,823,821,1,0,0,0,823,
  	824,1,0,0,0,824,828,1,0,0,0,825,827,5,95,0,0,826,825,1,0,0,0,827,830,
  	1,0,0,0,828,826,1,0,0,0,828,829,1,0,0,0,829,97,1,0,0,0,830,828,1,0,0,
  	0,831,835,5,58,0,0,832,835,5,59,0,0,833,835,3,82,41,0,834,831,1,0,0,0,
  	834,832,1,0,0,0,834,833,1,0,0,0,835,99,1,0,0,0,836,837,5,19,0,0,837,838,
  	5,1,0,0,838,842,3,88,44,0,839,841,5,95,0,0,840,839,1,0,0,0,841,844,1,
  	0,0,0,842,840,1,0,0,0,842,843,1,0,0,0,843,101,1,0,0,0,844,842,1,0,0,0,
  	845,846,7,10,0,0,846,103,1,0,0,0,121,107,116,119,122,125,129,132,141,
  	147,153,161,167,173,181,187,193,198,201,208,216,220,222,225,232,241,248,
  	252,256,258,265,271,274,281,293,298,303,308,312,317,327,332,343,348,353,
  	357,362,367,373,379,384,390,396,400,407,413,421,427,433,441,446,459,464,
  	468,474,483,492,500,505,510,513,516,520,528,532,537,557,564,573,580,597,
  	604,606,610,612,619,625,633,639,657,660,664,674,678,681,692,698,701,708,
  	715,720,725,732,735,742,748,755,763,769,772,777,790,796,801,804,809,813,
  	819,823,828,834,842
  };
  staticData->serializedATN = antlr4::atn::SerializedATNView(serializedATNSegment, sizeof(serializedATNSegment) / sizeof(serializedATNSegment[0]));

  antlr4::atn::ATNDeserializer deserializer;
  staticData->atn = deserializer.deserialize(staticData->serializedATN);

  const size_t count = staticData->atn->getNumberOfDecisions();
  staticData->decisionToDFA.reserve(count);
  for (size_t i = 0; i < count; i++) { 
    staticData->decisionToDFA.emplace_back(staticData->atn->getDecisionState(i), i);
  }
  agreeParserStaticData = std::move(staticData);
}

}

AGrEeParser::AGrEeParser(TokenStream *input) : AGrEeParser(input, antlr4::atn::ParserATNSimulatorOptions()) {}

AGrEeParser::AGrEeParser(TokenStream *input, const antlr4::atn::ParserATNSimulatorOptions &options) : Parser(input) {
  AGrEeParser::initialize();
  _interpreter = new atn::ParserATNSimulator(this, *agreeParserStaticData->atn, agreeParserStaticData->decisionToDFA, agreeParserStaticData->sharedContextCache, options);
}

AGrEeParser::~AGrEeParser() {
  delete _interpreter;
}

const atn::ATN& AGrEeParser::getATN() const {
  return *agreeParserStaticData->atn;
}

std::string AGrEeParser::getGrammarFileName() const {
  return "AGrEe.g4";
}

const std::vector<std::string>& AGrEeParser::getRuleNames() const {
  return agreeParserStaticData->ruleNames;
}

const dfa::Vocabulary& AGrEeParser::getVocabulary() const {
  return agreeParserStaticData->vocabulary;
}

antlr4::atn::SerializedATNView AGrEeParser::getSerializedATN() const {
  return agreeParserStaticData->serializedATN;
}


//----------------- ProgramContext ------------------------------------------------------------------

AGrEeParser::ProgramContext::ProgramContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

tree::TerminalNode* AGrEeParser::ProgramContext::PROGRAM() {
  return getToken(AGrEeParser::PROGRAM, 0);
}

AGrEeParser::BodyContext* AGrEeParser::ProgramContext::body() {
  return getRuleContext<AGrEeParser::BodyContext>(0);
}

tree::TerminalNode* AGrEeParser::ProgramContext::EOF() {
  return getToken(AGrEeParser::EOF, 0);
}

AGrEeParser::IdentContext* AGrEeParser::ProgramContext::ident() {
  return getRuleContext<AGrEeParser::IdentContext>(0);
}

std::vector<tree::TerminalNode *> AGrEeParser::ProgramContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::ProgramContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}

AGrEeParser::InSecContext* AGrEeParser::ProgramContext::inSec() {
  return getRuleContext<AGrEeParser::InSecContext>(0);
}

AGrEeParser::ParSecContext* AGrEeParser::ProgramContext::parSec() {
  return getRuleContext<AGrEeParser::ParSecContext>(0);
}

AGrEeParser::StatesSecContext* AGrEeParser::ProgramContext::statesSec() {
  return getRuleContext<AGrEeParser::StatesSecContext>(0);
}

AGrEeParser::OutSecContext* AGrEeParser::ProgramContext::outSec() {
  return getRuleContext<AGrEeParser::OutSecContext>(0);
}

AGrEeParser::TrainingSecContext* AGrEeParser::ProgramContext::trainingSec() {
  return getRuleContext<AGrEeParser::TrainingSecContext>(0);
}


size_t AGrEeParser::ProgramContext::getRuleIndex() const {
  return AGrEeParser::RuleProgram;
}

void AGrEeParser::ProgramContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterProgram(this);
}

void AGrEeParser::ProgramContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitProgram(this);
}


std::any AGrEeParser::ProgramContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitProgram(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::ProgramContext* AGrEeParser::program() {
  ProgramContext *_localctx = _tracker.createInstance<ProgramContext>(_ctx, getState());
  enterRule(_localctx, 0, AGrEeParser::RuleProgram);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    size_t alt;
    enterOuterAlt(_localctx, 1);
    setState(107);
    _errHandler->sync(this);
    _la = _input->LA(1);
    while (_la == AGrEeParser::NL) {
      setState(104);
      match(AGrEeParser::NL);
      setState(109);
      _errHandler->sync(this);
      _la = _input->LA(1);
    }
    setState(110);
    match(AGrEeParser::PROGRAM);
    setState(111);
    antlrcpp::downCast<ProgramContext *>(_localctx)->name = ident();
    setState(112);
    match(AGrEeParser::T__0);
    setState(114); 
    _errHandler->sync(this);
    alt = 1;
    do {
      switch (alt) {
        case 1: {
              setState(113);
              match(AGrEeParser::NL);
              break;
            }

      default:
        throw NoViableAltException(this);
      }
      setState(116); 
      _errHandler->sync(this);
      alt = getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 1, _ctx);
    } while (alt != 2 && alt != atn::ATN::INVALID_ALT_NUMBER);
    setState(119);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (_la == AGrEeParser::IN) {
      setState(118);
      inSec();
    }
    setState(122);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (_la == AGrEeParser::PAR) {
      setState(121);
      parSec();
    }
    setState(125);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (_la == AGrEeParser::STATES) {
      setState(124);
      statesSec();
    }
    setState(127);
    body();
    setState(129);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (_la == AGrEeParser::OUT) {
      setState(128);
      outSec();
    }
    setState(132);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (_la == AGrEeParser::TRAINING) {
      setState(131);
      trainingSec();
    }
    setState(134);
    match(AGrEeParser::EOF);
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- InSecContext ------------------------------------------------------------------

AGrEeParser::InSecContext::InSecContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

tree::TerminalNode* AGrEeParser::InSecContext::IN() {
  return getToken(AGrEeParser::IN, 0);
}

std::vector<tree::TerminalNode *> AGrEeParser::InSecContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::InSecContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}

std::vector<AGrEeParser::TensorDeclContext *> AGrEeParser::InSecContext::tensorDecl() {
  return getRuleContexts<AGrEeParser::TensorDeclContext>();
}

AGrEeParser::TensorDeclContext* AGrEeParser::InSecContext::tensorDecl(size_t i) {
  return getRuleContext<AGrEeParser::TensorDeclContext>(i);
}


size_t AGrEeParser::InSecContext::getRuleIndex() const {
  return AGrEeParser::RuleInSec;
}

void AGrEeParser::InSecContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterInSec(this);
}

void AGrEeParser::InSecContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitInSec(this);
}


std::any AGrEeParser::InSecContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitInSec(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::InSecContext* AGrEeParser::inSec() {
  InSecContext *_localctx = _tracker.createInstance<InSecContext>(_ctx, getState());
  enterRule(_localctx, 2, AGrEeParser::RuleInSec);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    size_t alt;
    enterOuterAlt(_localctx, 1);
    setState(136);
    match(AGrEeParser::IN);
    setState(137);
    match(AGrEeParser::T__0);
    setState(141);
    _errHandler->sync(this);
    _la = _input->LA(1);
    while (_la == AGrEeParser::NL) {
      setState(138);
      match(AGrEeParser::NL);
      setState(143);
      _errHandler->sync(this);
      _la = _input->LA(1);
    }
    setState(145); 
    _errHandler->sync(this);
    _la = _input->LA(1);
    do {
      setState(144);
      tensorDecl();
      setState(147); 
      _errHandler->sync(this);
      _la = _input->LA(1);
    } while ((((_la & ~ 0x3fULL) == 0) &&
      ((1ULL << _la) & 7340032) != 0));
    setState(149);
    match(AGrEeParser::T__1);
    setState(153);
    _errHandler->sync(this);
    alt = getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 9, _ctx);
    while (alt != 2 && alt != atn::ATN::INVALID_ALT_NUMBER) {
      if (alt == 1) {
        setState(150);
        match(AGrEeParser::NL); 
      }
      setState(155);
      _errHandler->sync(this);
      alt = getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 9, _ctx);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- ParSecContext ------------------------------------------------------------------

AGrEeParser::ParSecContext::ParSecContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

tree::TerminalNode* AGrEeParser::ParSecContext::PAR() {
  return getToken(AGrEeParser::PAR, 0);
}

std::vector<tree::TerminalNode *> AGrEeParser::ParSecContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::ParSecContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}

std::vector<AGrEeParser::ParDeclContext *> AGrEeParser::ParSecContext::parDecl() {
  return getRuleContexts<AGrEeParser::ParDeclContext>();
}

AGrEeParser::ParDeclContext* AGrEeParser::ParSecContext::parDecl(size_t i) {
  return getRuleContext<AGrEeParser::ParDeclContext>(i);
}


size_t AGrEeParser::ParSecContext::getRuleIndex() const {
  return AGrEeParser::RuleParSec;
}

void AGrEeParser::ParSecContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterParSec(this);
}

void AGrEeParser::ParSecContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitParSec(this);
}


std::any AGrEeParser::ParSecContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitParSec(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::ParSecContext* AGrEeParser::parSec() {
  ParSecContext *_localctx = _tracker.createInstance<ParSecContext>(_ctx, getState());
  enterRule(_localctx, 4, AGrEeParser::RuleParSec);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    size_t alt;
    enterOuterAlt(_localctx, 1);
    setState(156);
    match(AGrEeParser::PAR);
    setState(157);
    match(AGrEeParser::T__0);
    setState(161);
    _errHandler->sync(this);
    _la = _input->LA(1);
    while (_la == AGrEeParser::NL) {
      setState(158);
      match(AGrEeParser::NL);
      setState(163);
      _errHandler->sync(this);
      _la = _input->LA(1);
    }
    setState(165); 
    _errHandler->sync(this);
    _la = _input->LA(1);
    do {
      setState(164);
      parDecl();
      setState(167); 
      _errHandler->sync(this);
      _la = _input->LA(1);
    } while (_la == AGrEeParser::ZERO

    || _la == AGrEeParser::RAND);
    setState(169);
    match(AGrEeParser::T__1);
    setState(173);
    _errHandler->sync(this);
    alt = getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 12, _ctx);
    while (alt != 2 && alt != atn::ATN::INVALID_ALT_NUMBER) {
      if (alt == 1) {
        setState(170);
        match(AGrEeParser::NL); 
      }
      setState(175);
      _errHandler->sync(this);
      alt = getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 12, _ctx);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- StatesSecContext ------------------------------------------------------------------

AGrEeParser::StatesSecContext::StatesSecContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

tree::TerminalNode* AGrEeParser::StatesSecContext::STATES() {
  return getToken(AGrEeParser::STATES, 0);
}

std::vector<tree::TerminalNode *> AGrEeParser::StatesSecContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::StatesSecContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}

std::vector<AGrEeParser::ParDeclContext *> AGrEeParser::StatesSecContext::parDecl() {
  return getRuleContexts<AGrEeParser::ParDeclContext>();
}

AGrEeParser::ParDeclContext* AGrEeParser::StatesSecContext::parDecl(size_t i) {
  return getRuleContext<AGrEeParser::ParDeclContext>(i);
}


size_t AGrEeParser::StatesSecContext::getRuleIndex() const {
  return AGrEeParser::RuleStatesSec;
}

void AGrEeParser::StatesSecContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterStatesSec(this);
}

void AGrEeParser::StatesSecContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitStatesSec(this);
}


std::any AGrEeParser::StatesSecContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitStatesSec(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::StatesSecContext* AGrEeParser::statesSec() {
  StatesSecContext *_localctx = _tracker.createInstance<StatesSecContext>(_ctx, getState());
  enterRule(_localctx, 6, AGrEeParser::RuleStatesSec);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    size_t alt;
    enterOuterAlt(_localctx, 1);
    setState(176);
    match(AGrEeParser::STATES);
    setState(177);
    match(AGrEeParser::T__0);
    setState(181);
    _errHandler->sync(this);
    _la = _input->LA(1);
    while (_la == AGrEeParser::NL) {
      setState(178);
      match(AGrEeParser::NL);
      setState(183);
      _errHandler->sync(this);
      _la = _input->LA(1);
    }
    setState(185); 
    _errHandler->sync(this);
    _la = _input->LA(1);
    do {
      setState(184);
      parDecl();
      setState(187); 
      _errHandler->sync(this);
      _la = _input->LA(1);
    } while (_la == AGrEeParser::ZERO

    || _la == AGrEeParser::RAND);
    setState(189);
    match(AGrEeParser::T__1);
    setState(193);
    _errHandler->sync(this);
    alt = getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 15, _ctx);
    while (alt != 2 && alt != atn::ATN::INVALID_ALT_NUMBER) {
      if (alt == 1) {
        setState(190);
        match(AGrEeParser::NL); 
      }
      setState(195);
      _errHandler->sync(this);
      alt = getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 15, _ctx);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- TensorDeclContext ------------------------------------------------------------------

AGrEeParser::TensorDeclContext::TensorDeclContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

AGrEeParser::ShapeContext* AGrEeParser::TensorDeclContext::shape() {
  return getRuleContext<AGrEeParser::ShapeContext>(0);
}

AGrEeParser::IdentContext* AGrEeParser::TensorDeclContext::ident() {
  return getRuleContext<AGrEeParser::IdentContext>(0);
}

tree::TerminalNode* AGrEeParser::TensorDeclContext::STATIC() {
  return getToken(AGrEeParser::STATIC, 0);
}

tree::TerminalNode* AGrEeParser::TensorDeclContext::SEQUENCE() {
  return getToken(AGrEeParser::SEQUENCE, 0);
}

std::vector<tree::TerminalNode *> AGrEeParser::TensorDeclContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::TensorDeclContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}

tree::TerminalNode* AGrEeParser::TensorDeclContext::GRAD() {
  return getToken(AGrEeParser::GRAD, 0);
}


size_t AGrEeParser::TensorDeclContext::getRuleIndex() const {
  return AGrEeParser::RuleTensorDecl;
}

void AGrEeParser::TensorDeclContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterTensorDecl(this);
}

void AGrEeParser::TensorDeclContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitTensorDecl(this);
}


std::any AGrEeParser::TensorDeclContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitTensorDecl(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::TensorDeclContext* AGrEeParser::tensorDecl() {
  TensorDeclContext *_localctx = _tracker.createInstance<TensorDeclContext>(_ctx, getState());
  enterRule(_localctx, 8, AGrEeParser::RuleTensorDecl);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(201);
    _errHandler->sync(this);
    switch (_input->LA(1)) {
      case AGrEeParser::STATIC: {
        setState(196);
        match(AGrEeParser::STATIC);
        break;
      }

      case AGrEeParser::SEQUENCE:
      case AGrEeParser::GRAD: {
        setState(198);
        _errHandler->sync(this);

        _la = _input->LA(1);
        if (_la == AGrEeParser::GRAD) {
          setState(197);
          match(AGrEeParser::GRAD);
        }
        setState(200);
        match(AGrEeParser::SEQUENCE);
        break;
      }

    default:
      throw NoViableAltException(this);
    }
    setState(203);
    antlrcpp::downCast<TensorDeclContext *>(_localctx)->name = ident();
    setState(204);
    shape();
    setState(208);
    _errHandler->sync(this);
    _la = _input->LA(1);
    while (_la == AGrEeParser::NL) {
      setState(205);
      match(AGrEeParser::NL);
      setState(210);
      _errHandler->sync(this);
      _la = _input->LA(1);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- ParDeclContext ------------------------------------------------------------------

AGrEeParser::ParDeclContext::ParDeclContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

AGrEeParser::ShapeContext* AGrEeParser::ParDeclContext::shape() {
  return getRuleContext<AGrEeParser::ShapeContext>(0);
}

AGrEeParser::IdentContext* AGrEeParser::ParDeclContext::ident() {
  return getRuleContext<AGrEeParser::IdentContext>(0);
}

tree::TerminalNode* AGrEeParser::ParDeclContext::ZERO() {
  return getToken(AGrEeParser::ZERO, 0);
}

tree::TerminalNode* AGrEeParser::ParDeclContext::RAND() {
  return getToken(AGrEeParser::RAND, 0);
}

tree::TerminalNode* AGrEeParser::ParDeclContext::GRADLESS() {
  return getToken(AGrEeParser::GRADLESS, 0);
}

std::vector<tree::TerminalNode *> AGrEeParser::ParDeclContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::ParDeclContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}

tree::TerminalNode* AGrEeParser::ParDeclContext::WITH() {
  return getToken(AGrEeParser::WITH, 0);
}

tree::TerminalNode* AGrEeParser::ParDeclContext::SEED() {
  return getToken(AGrEeParser::SEED, 0);
}

tree::TerminalNode* AGrEeParser::ParDeclContext::SCALE() {
  return getToken(AGrEeParser::SCALE, 0);
}

tree::TerminalNode* AGrEeParser::ParDeclContext::INT() {
  return getToken(AGrEeParser::INT, 0);
}

AGrEeParser::NumberContext* AGrEeParser::ParDeclContext::number() {
  return getRuleContext<AGrEeParser::NumberContext>(0);
}


size_t AGrEeParser::ParDeclContext::getRuleIndex() const {
  return AGrEeParser::RuleParDecl;
}

void AGrEeParser::ParDeclContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterParDecl(this);
}

void AGrEeParser::ParDeclContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitParDecl(this);
}


std::any AGrEeParser::ParDeclContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitParDecl(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::ParDeclContext* AGrEeParser::parDecl() {
  ParDeclContext *_localctx = _tracker.createInstance<ParDeclContext>(_ctx, getState());
  enterRule(_localctx, 10, AGrEeParser::RuleParDecl);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(222);
    _errHandler->sync(this);
    switch (_input->LA(1)) {
      case AGrEeParser::ZERO: {
        setState(211);
        match(AGrEeParser::ZERO);
        break;
      }

      case AGrEeParser::RAND: {
        setState(212);
        match(AGrEeParser::RAND);
        setState(216);
        _errHandler->sync(this);

        switch (getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 19, _ctx)) {
        case 1: {
          setState(213);
          match(AGrEeParser::WITH);
          setState(214);
          match(AGrEeParser::SEED);
          setState(215);
          antlrcpp::downCast<ParDeclContext *>(_localctx)->seed = match(AGrEeParser::INT);
          break;
        }

        default:
          break;
        }
        setState(220);
        _errHandler->sync(this);

        switch (getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 20, _ctx)) {
        case 1: {
          setState(218);
          match(AGrEeParser::SCALE);
          setState(219);
          antlrcpp::downCast<ParDeclContext *>(_localctx)->scale = number();
          break;
        }

        default:
          break;
        }
        break;
      }

    default:
      throw NoViableAltException(this);
    }
    setState(225);
    _errHandler->sync(this);

    switch (getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 22, _ctx)) {
    case 1: {
      setState(224);
      match(AGrEeParser::GRADLESS);
      break;
    }

    default:
      break;
    }
    setState(227);
    antlrcpp::downCast<ParDeclContext *>(_localctx)->name = ident();
    setState(228);
    shape();
    setState(232);
    _errHandler->sync(this);
    _la = _input->LA(1);
    while (_la == AGrEeParser::NL) {
      setState(229);
      match(AGrEeParser::NL);
      setState(234);
      _errHandler->sync(this);
      _la = _input->LA(1);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- ShapeContext ------------------------------------------------------------------

AGrEeParser::ShapeContext::ShapeContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

std::vector<AGrEeParser::DimContext *> AGrEeParser::ShapeContext::dim() {
  return getRuleContexts<AGrEeParser::DimContext>();
}

AGrEeParser::DimContext* AGrEeParser::ShapeContext::dim(size_t i) {
  return getRuleContext<AGrEeParser::DimContext>(i);
}

tree::TerminalNode* AGrEeParser::ShapeContext::INT_T() {
  return getToken(AGrEeParser::INT_T, 0);
}

tree::TerminalNode* AGrEeParser::ShapeContext::FLOAT_T() {
  return getToken(AGrEeParser::FLOAT_T, 0);
}


size_t AGrEeParser::ShapeContext::getRuleIndex() const {
  return AGrEeParser::RuleShape;
}

void AGrEeParser::ShapeContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterShape(this);
}

void AGrEeParser::ShapeContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitShape(this);
}


std::any AGrEeParser::ShapeContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitShape(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::ShapeContext* AGrEeParser::shape() {
  ShapeContext *_localctx = _tracker.createInstance<ShapeContext>(_ctx, getState());
  enterRule(_localctx, 12, AGrEeParser::RuleShape);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    setState(248);
    _errHandler->sync(this);
    switch (_input->LA(1)) {
      case AGrEeParser::T__2: {
        enterOuterAlt(_localctx, 1);
        setState(235);
        match(AGrEeParser::T__2);
        setState(236);
        dim();
        setState(241);
        _errHandler->sync(this);
        _la = _input->LA(1);
        while (_la == AGrEeParser::T__3) {
          setState(237);
          match(AGrEeParser::T__3);
          setState(238);
          dim();
          setState(243);
          _errHandler->sync(this);
          _la = _input->LA(1);
        }
        setState(244);
        match(AGrEeParser::T__4);
        break;
      }

      case AGrEeParser::INT_T: {
        enterOuterAlt(_localctx, 2);
        setState(246);
        match(AGrEeParser::INT_T);
        break;
      }

      case AGrEeParser::FLOAT_T: {
        enterOuterAlt(_localctx, 3);
        setState(247);
        match(AGrEeParser::FLOAT_T);
        break;
      }

    default:
      throw NoViableAltException(this);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- DimContext ------------------------------------------------------------------

AGrEeParser::DimContext::DimContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

tree::TerminalNode* AGrEeParser::DimContext::INT() {
  return getToken(AGrEeParser::INT, 0);
}

AGrEeParser::IdentContext* AGrEeParser::DimContext::ident() {
  return getRuleContext<AGrEeParser::IdentContext>(0);
}


size_t AGrEeParser::DimContext::getRuleIndex() const {
  return AGrEeParser::RuleDim;
}

void AGrEeParser::DimContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterDim(this);
}

void AGrEeParser::DimContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitDim(this);
}


std::any AGrEeParser::DimContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitDim(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::DimContext* AGrEeParser::dim() {
  DimContext *_localctx = _tracker.createInstance<DimContext>(_ctx, getState());
  enterRule(_localctx, 14, AGrEeParser::RuleDim);

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    setState(252);
    _errHandler->sync(this);
    switch (_input->LA(1)) {
      case AGrEeParser::INT: {
        enterOuterAlt(_localctx, 1);
        setState(250);
        match(AGrEeParser::INT);
        break;
      }

      case AGrEeParser::WITH:
      case AGrEeParser::SEED:
      case AGrEeParser::SCALE:
      case AGrEeParser::GRADLESS:
      case AGrEeParser::TOL:
      case AGrEeParser::FOR:
      case AGrEeParser::STEPS:
      case AGrEeParser::DO:
      case AGrEeParser::THROW:
      case AGrEeParser::LOGGING:
      case AGrEeParser::EVERY:
      case AGrEeParser::NORM:
      case AGrEeParser::CLIP:
      case AGrEeParser::CONTRIBUTION:
      case AGrEeParser::NODE:
      case AGrEeParser::OFF:
      case AGrEeParser::INF:
      case AGrEeParser::ID: {
        enterOuterAlt(_localctx, 2);
        setState(251);
        ident();
        break;
      }

    default:
      throw NoViableAltException(this);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- BodyContext ------------------------------------------------------------------

AGrEeParser::BodyContext::BodyContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

std::vector<AGrEeParser::StatementContext *> AGrEeParser::BodyContext::statement() {
  return getRuleContexts<AGrEeParser::StatementContext>();
}

AGrEeParser::StatementContext* AGrEeParser::BodyContext::statement(size_t i) {
  return getRuleContext<AGrEeParser::StatementContext>(i);
}

std::vector<tree::TerminalNode *> AGrEeParser::BodyContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::BodyContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}


size_t AGrEeParser::BodyContext::getRuleIndex() const {
  return AGrEeParser::RuleBody;
}

void AGrEeParser::BodyContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterBody(this);
}

void AGrEeParser::BodyContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitBody(this);
}


std::any AGrEeParser::BodyContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitBody(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::BodyContext* AGrEeParser::body() {
  BodyContext *_localctx = _tracker.createInstance<BodyContext>(_ctx, getState());
  enterRule(_localctx, 16, AGrEeParser::RuleBody);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(258);
    _errHandler->sync(this);
    _la = _input->LA(1);
    while ((((_la & ~ 0x3fULL) == 0) &&
      ((1ULL << _la) & -2196775106552) != 0) || ((((_la - 66) & ~ 0x3fULL) == 0) &&
      ((1ULL << (_la - 66)) & 1006828545) != 0)) {
      setState(256);
      _errHandler->sync(this);
      switch (_input->LA(1)) {
        case AGrEeParser::T__2:
        case AGrEeParser::T__10:
        case AGrEeParser::FIXPOINT:
        case AGrEeParser::RECURRENT:
        case AGrEeParser::IF:
        case AGrEeParser::MAX:
        case AGrEeParser::MIN:
        case AGrEeParser::WITH:
        case AGrEeParser::SEED:
        case AGrEeParser::SCALE:
        case AGrEeParser::GRADLESS:
        case AGrEeParser::TOL:
        case AGrEeParser::FOR:
        case AGrEeParser::STEPS:
        case AGrEeParser::DO:
        case AGrEeParser::THROW:
        case AGrEeParser::LOGGING:
        case AGrEeParser::EVERY:
        case AGrEeParser::NORM:
        case AGrEeParser::CLIP:
        case AGrEeParser::CONTRIBUTION:
        case AGrEeParser::NODE:
        case AGrEeParser::OFF:
        case AGrEeParser::INF:
        case AGrEeParser::SUM:
        case AGrEeParser::PROD:
        case AGrEeParser::FORALL:
        case AGrEeParser::EXISTS:
        case AGrEeParser::NOT:
        case AGrEeParser::MINUS:
        case AGrEeParser::SQRT:
        case AGrEeParser::LN:
        case AGrEeParser::LOG2:
        case AGrEeParser::LOG10:
        case AGrEeParser::TANH:
        case AGrEeParser::BAR:
        case AGrEeParser::FLOAT:
        case AGrEeParser::INT:
        case AGrEeParser::ID: {
          setState(254);
          statement();
          break;
        }

        case AGrEeParser::NL: {
          setState(255);
          match(AGrEeParser::NL);
          break;
        }

      default:
        throw NoViableAltException(this);
      }
      setState(260);
      _errHandler->sync(this);
      _la = _input->LA(1);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- StatementContext ------------------------------------------------------------------

AGrEeParser::StatementContext::StatementContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

AGrEeParser::AssignmentContext* AGrEeParser::StatementContext::assignment() {
  return getRuleContext<AGrEeParser::AssignmentContext>(0);
}

std::vector<tree::TerminalNode *> AGrEeParser::StatementContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::StatementContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}

AGrEeParser::ExprContext* AGrEeParser::StatementContext::expr() {
  return getRuleContext<AGrEeParser::ExprContext>(0);
}

AGrEeParser::LoopContext* AGrEeParser::StatementContext::loop() {
  return getRuleContext<AGrEeParser::LoopContext>(0);
}


size_t AGrEeParser::StatementContext::getRuleIndex() const {
  return AGrEeParser::RuleStatement;
}

void AGrEeParser::StatementContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterStatement(this);
}

void AGrEeParser::StatementContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitStatement(this);
}


std::any AGrEeParser::StatementContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitStatement(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::StatementContext* AGrEeParser::statement() {
  StatementContext *_localctx = _tracker.createInstance<StatementContext>(_ctx, getState());
  enterRule(_localctx, 18, AGrEeParser::RuleStatement);

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    size_t alt;
    setState(274);
    _errHandler->sync(this);
    switch (getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 31, _ctx)) {
    case 1: {
      enterOuterAlt(_localctx, 1);
      setState(261);
      assignment();
      setState(263); 
      _errHandler->sync(this);
      alt = 1;
      do {
        switch (alt) {
          case 1: {
                setState(262);
                match(AGrEeParser::NL);
                break;
              }

        default:
          throw NoViableAltException(this);
        }
        setState(265); 
        _errHandler->sync(this);
        alt = getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 29, _ctx);
      } while (alt != 2 && alt != atn::ATN::INVALID_ALT_NUMBER);
      break;
    }

    case 2: {
      enterOuterAlt(_localctx, 2);
      setState(267);
      expr();
      setState(269); 
      _errHandler->sync(this);
      alt = 1;
      do {
        switch (alt) {
          case 1: {
                setState(268);
                match(AGrEeParser::NL);
                break;
              }

        default:
          throw NoViableAltException(this);
        }
        setState(271); 
        _errHandler->sync(this);
        alt = getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 30, _ctx);
      } while (alt != 2 && alt != atn::ATN::INVALID_ALT_NUMBER);
      break;
    }

    case 3: {
      enterOuterAlt(_localctx, 3);
      setState(273);
      loop();
      break;
    }

    default:
      break;
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- AssignmentContext ------------------------------------------------------------------

AGrEeParser::AssignmentContext::AssignmentContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

AGrEeParser::LhsContext* AGrEeParser::AssignmentContext::lhs() {
  return getRuleContext<AGrEeParser::LhsContext>(0);
}

tree::TerminalNode* AGrEeParser::AssignmentContext::ASSIGN() {
  return getToken(AGrEeParser::ASSIGN, 0);
}

AGrEeParser::ExprContext* AGrEeParser::AssignmentContext::expr() {
  return getRuleContext<AGrEeParser::ExprContext>(0);
}

std::vector<tree::TerminalNode *> AGrEeParser::AssignmentContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::AssignmentContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}


size_t AGrEeParser::AssignmentContext::getRuleIndex() const {
  return AGrEeParser::RuleAssignment;
}

void AGrEeParser::AssignmentContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterAssignment(this);
}

void AGrEeParser::AssignmentContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitAssignment(this);
}


std::any AGrEeParser::AssignmentContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitAssignment(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::AssignmentContext* AGrEeParser::assignment() {
  AssignmentContext *_localctx = _tracker.createInstance<AssignmentContext>(_ctx, getState());
  enterRule(_localctx, 20, AGrEeParser::RuleAssignment);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(276);
    lhs();
    setState(277);
    match(AGrEeParser::ASSIGN);
    setState(281);
    _errHandler->sync(this);
    _la = _input->LA(1);
    while (_la == AGrEeParser::NL) {
      setState(278);
      match(AGrEeParser::NL);
      setState(283);
      _errHandler->sync(this);
      _la = _input->LA(1);
    }
    setState(284);
    expr();
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- LhsContext ------------------------------------------------------------------

AGrEeParser::LhsContext::LhsContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

AGrEeParser::IdentContext* AGrEeParser::LhsContext::ident() {
  return getRuleContext<AGrEeParser::IdentContext>(0);
}

std::vector<AGrEeParser::IndexListContext *> AGrEeParser::LhsContext::indexList() {
  return getRuleContexts<AGrEeParser::IndexListContext>();
}

AGrEeParser::IndexListContext* AGrEeParser::LhsContext::indexList(size_t i) {
  return getRuleContext<AGrEeParser::IndexListContext>(i);
}


size_t AGrEeParser::LhsContext::getRuleIndex() const {
  return AGrEeParser::RuleLhs;
}

void AGrEeParser::LhsContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterLhs(this);
}

void AGrEeParser::LhsContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitLhs(this);
}


std::any AGrEeParser::LhsContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitLhs(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::LhsContext* AGrEeParser::lhs() {
  LhsContext *_localctx = _tracker.createInstance<LhsContext>(_ctx, getState());
  enterRule(_localctx, 22, AGrEeParser::RuleLhs);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(286);
    ident();
    setState(293);
    _errHandler->sync(this);
    _la = _input->LA(1);
    while (_la == AGrEeParser::T__2) {
      setState(287);
      match(AGrEeParser::T__2);
      setState(288);
      indexList();
      setState(289);
      match(AGrEeParser::T__4);
      setState(295);
      _errHandler->sync(this);
      _la = _input->LA(1);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- LoopContext ------------------------------------------------------------------

AGrEeParser::LoopContext::LoopContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

std::vector<tree::TerminalNode *> AGrEeParser::LoopContext::LOOP() {
  return getTokens(AGrEeParser::LOOP);
}

tree::TerminalNode* AGrEeParser::LoopContext::LOOP(size_t i) {
  return getToken(AGrEeParser::LOOP, i);
}

AGrEeParser::BodyContext* AGrEeParser::LoopContext::body() {
  return getRuleContext<AGrEeParser::BodyContext>(0);
}

tree::TerminalNode* AGrEeParser::LoopContext::END() {
  return getToken(AGrEeParser::END, 0);
}

tree::TerminalNode* AGrEeParser::LoopContext::FIXPOINT() {
  return getToken(AGrEeParser::FIXPOINT, 0);
}

tree::TerminalNode* AGrEeParser::LoopContext::RECURRENT() {
  return getToken(AGrEeParser::RECURRENT, 0);
}

tree::TerminalNode* AGrEeParser::LoopContext::WARM_START() {
  return getToken(AGrEeParser::WARM_START, 0);
}

tree::TerminalNode* AGrEeParser::LoopContext::TOL() {
  return getToken(AGrEeParser::TOL, 0);
}

AGrEeParser::NumberContext* AGrEeParser::LoopContext::number() {
  return getRuleContext<AGrEeParser::NumberContext>(0);
}

tree::TerminalNode* AGrEeParser::LoopContext::FOR() {
  return getToken(AGrEeParser::FOR, 0);
}

std::vector<tree::TerminalNode *> AGrEeParser::LoopContext::STEPS() {
  return getTokens(AGrEeParser::STEPS);
}

tree::TerminalNode* AGrEeParser::LoopContext::STEPS(size_t i) {
  return getToken(AGrEeParser::STEPS, i);
}

tree::TerminalNode* AGrEeParser::LoopContext::INT() {
  return getToken(AGrEeParser::INT, 0);
}

tree::TerminalNode* AGrEeParser::LoopContext::DO() {
  return getToken(AGrEeParser::DO, 0);
}

std::vector<tree::TerminalNode *> AGrEeParser::LoopContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::LoopContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}

tree::TerminalNode* AGrEeParser::LoopContext::THROW() {
  return getToken(AGrEeParser::THROW, 0);
}

std::vector<AGrEeParser::IdentContext *> AGrEeParser::LoopContext::ident() {
  return getRuleContexts<AGrEeParser::IdentContext>();
}

AGrEeParser::IdentContext* AGrEeParser::LoopContext::ident(size_t i) {
  return getRuleContext<AGrEeParser::IdentContext>(i);
}


size_t AGrEeParser::LoopContext::getRuleIndex() const {
  return AGrEeParser::RuleLoop;
}

void AGrEeParser::LoopContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterLoop(this);
}

void AGrEeParser::LoopContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitLoop(this);
}


std::any AGrEeParser::LoopContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitLoop(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::LoopContext* AGrEeParser::loop() {
  LoopContext *_localctx = _tracker.createInstance<LoopContext>(_ctx, getState());
  enterRule(_localctx, 24, AGrEeParser::RuleLoop);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    size_t alt;
    enterOuterAlt(_localctx, 1);
    setState(296);
    _la = _input->LA(1);
    if (!(_la == AGrEeParser::FIXPOINT

    || _la == AGrEeParser::RECURRENT)) {
    _errHandler->recoverInline(this);
    }
    else {
      _errHandler->reportMatch(this);
      consume();
    }
    setState(298);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (_la == AGrEeParser::WARM_START) {
      setState(297);
      match(AGrEeParser::WARM_START);
    }
    setState(300);
    match(AGrEeParser::LOOP);
    setState(303);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (_la == AGrEeParser::TOL) {
      setState(301);
      match(AGrEeParser::TOL);
      setState(302);
      number();
    }
    setState(308);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (_la == AGrEeParser::FOR) {
      setState(305);
      match(AGrEeParser::FOR);
      setState(306);
      match(AGrEeParser::STEPS);
      setState(307);
      match(AGrEeParser::INT);
    }
    setState(312);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (_la == AGrEeParser::DO) {
      setState(310);
      match(AGrEeParser::DO);
      setState(311);
      match(AGrEeParser::STEPS);
    }
    setState(315); 
    _errHandler->sync(this);
    alt = 1;
    do {
      switch (alt) {
        case 1: {
              setState(314);
              match(AGrEeParser::NL);
              break;
            }

      default:
        throw NoViableAltException(this);
      }
      setState(317); 
      _errHandler->sync(this);
      alt = getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 38, _ctx);
    } while (alt != 2 && alt != atn::ATN::INVALID_ALT_NUMBER);
    setState(319);
    body();
    setState(320);
    match(AGrEeParser::END);
    setState(321);
    match(AGrEeParser::LOOP);
    setState(327);
    _errHandler->sync(this);

    switch (getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 39, _ctx)) {
    case 1: {
      setState(322);
      match(AGrEeParser::THROW);
      setState(323);
      match(AGrEeParser::T__5);
      setState(324);
      ident();
      setState(325);
      ident();
      break;
    }

    default:
      break;
    }
    setState(332);
    _errHandler->sync(this);
    alt = getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 40, _ctx);
    while (alt != 2 && alt != atn::ATN::INVALID_ALT_NUMBER) {
      if (alt == 1) {
        setState(329);
        match(AGrEeParser::NL); 
      }
      setState(334);
      _errHandler->sync(this);
      alt = getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 40, _ctx);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- ExprContext ------------------------------------------------------------------

AGrEeParser::ExprContext::ExprContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}


size_t AGrEeParser::ExprContext::getRuleIndex() const {
  return AGrEeParser::RuleExpr;
}

void AGrEeParser::ExprContext::copyFrom(ExprContext *ctx) {
  ParserRuleContext::copyFrom(ctx);
}

//----------------- IfThenElseContext ------------------------------------------------------------------

tree::TerminalNode* AGrEeParser::IfThenElseContext::IF() {
  return getToken(AGrEeParser::IF, 0);
}

tree::TerminalNode* AGrEeParser::IfThenElseContext::THEN() {
  return getToken(AGrEeParser::THEN, 0);
}

tree::TerminalNode* AGrEeParser::IfThenElseContext::ELSE() {
  return getToken(AGrEeParser::ELSE, 0);
}

std::vector<AGrEeParser::ExprContext *> AGrEeParser::IfThenElseContext::expr() {
  return getRuleContexts<AGrEeParser::ExprContext>();
}

AGrEeParser::ExprContext* AGrEeParser::IfThenElseContext::expr(size_t i) {
  return getRuleContext<AGrEeParser::ExprContext>(i);
}

AGrEeParser::IfThenElseContext::IfThenElseContext(ExprContext *ctx) { copyFrom(ctx); }

void AGrEeParser::IfThenElseContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterIfThenElse(this);
}
void AGrEeParser::IfThenElseContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitIfThenElse(this);
}

std::any AGrEeParser::IfThenElseContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitIfThenElse(this);
  else
    return visitor->visitChildren(this);
}
//----------------- PlainContext ------------------------------------------------------------------

AGrEeParser::ImplExprContext* AGrEeParser::PlainContext::implExpr() {
  return getRuleContext<AGrEeParser::ImplExprContext>(0);
}

AGrEeParser::PlainContext::PlainContext(ExprContext *ctx) { copyFrom(ctx); }

void AGrEeParser::PlainContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterPlain(this);
}
void AGrEeParser::PlainContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitPlain(this);
}

std::any AGrEeParser::PlainContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitPlain(this);
  else
    return visitor->visitChildren(this);
}
AGrEeParser::ExprContext* AGrEeParser::expr() {
  ExprContext *_localctx = _tracker.createInstance<ExprContext>(_ctx, getState());
  enterRule(_localctx, 26, AGrEeParser::RuleExpr);

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    setState(343);
    _errHandler->sync(this);
    switch (_input->LA(1)) {
      case AGrEeParser::IF: {
        _localctx = _tracker.createInstance<AGrEeParser::IfThenElseContext>(_localctx);
        enterOuterAlt(_localctx, 1);
        setState(335);
        match(AGrEeParser::IF);
        setState(336);
        antlrcpp::downCast<IfThenElseContext *>(_localctx)->cond = expr();
        setState(337);
        match(AGrEeParser::THEN);
        setState(338);
        antlrcpp::downCast<IfThenElseContext *>(_localctx)->a = expr();
        setState(339);
        match(AGrEeParser::ELSE);
        setState(340);
        antlrcpp::downCast<IfThenElseContext *>(_localctx)->b = expr();
        break;
      }

      case AGrEeParser::T__2:
      case AGrEeParser::T__10:
      case AGrEeParser::MAX:
      case AGrEeParser::MIN:
      case AGrEeParser::WITH:
      case AGrEeParser::SEED:
      case AGrEeParser::SCALE:
      case AGrEeParser::GRADLESS:
      case AGrEeParser::TOL:
      case AGrEeParser::FOR:
      case AGrEeParser::STEPS:
      case AGrEeParser::DO:
      case AGrEeParser::THROW:
      case AGrEeParser::LOGGING:
      case AGrEeParser::EVERY:
      case AGrEeParser::NORM:
      case AGrEeParser::CLIP:
      case AGrEeParser::CONTRIBUTION:
      case AGrEeParser::NODE:
      case AGrEeParser::OFF:
      case AGrEeParser::INF:
      case AGrEeParser::SUM:
      case AGrEeParser::PROD:
      case AGrEeParser::FORALL:
      case AGrEeParser::EXISTS:
      case AGrEeParser::NOT:
      case AGrEeParser::MINUS:
      case AGrEeParser::SQRT:
      case AGrEeParser::LN:
      case AGrEeParser::LOG2:
      case AGrEeParser::LOG10:
      case AGrEeParser::TANH:
      case AGrEeParser::BAR:
      case AGrEeParser::FLOAT:
      case AGrEeParser::INT:
      case AGrEeParser::ID: {
        _localctx = _tracker.createInstance<AGrEeParser::PlainContext>(_localctx);
        enterOuterAlt(_localctx, 2);
        setState(342);
        implExpr();
        break;
      }

    default:
      throw NoViableAltException(this);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- ImplExprContext ------------------------------------------------------------------

AGrEeParser::ImplExprContext::ImplExprContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

AGrEeParser::OrExprContext* AGrEeParser::ImplExprContext::orExpr() {
  return getRuleContext<AGrEeParser::OrExprContext>(0);
}

tree::TerminalNode* AGrEeParser::ImplExprContext::IMPL() {
  return getToken(AGrEeParser::IMPL, 0);
}

AGrEeParser::ImplExprContext* AGrEeParser::ImplExprContext::implExpr() {
  return getRuleContext<AGrEeParser::ImplExprContext>(0);
}

AGrEeParser::SubContext* AGrEeParser::ImplExprContext::sub() {
  return getRuleContext<AGrEeParser::SubContext>(0);
}

std::vector<tree::TerminalNode *> AGrEeParser::ImplExprContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::ImplExprContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}


size_t AGrEeParser::ImplExprContext::getRuleIndex() const {
  return AGrEeParser::RuleImplExpr;
}

void AGrEeParser::ImplExprContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterImplExpr(this);
}

void AGrEeParser::ImplExprContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitImplExpr(this);
}


std::any AGrEeParser::ImplExprContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitImplExpr(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::ImplExprContext* AGrEeParser::implExpr() {
  ImplExprContext *_localctx = _tracker.createInstance<ImplExprContext>(_ctx, getState());
  enterRule(_localctx, 28, AGrEeParser::RuleImplExpr);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(345);
    orExpr();
    setState(357);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (_la == AGrEeParser::IMPL) {
      setState(346);
      match(AGrEeParser::IMPL);
      setState(348);
      _errHandler->sync(this);

      _la = _input->LA(1);
      if (_la == AGrEeParser::T__6) {
        setState(347);
        sub();
      }
      setState(353);
      _errHandler->sync(this);
      _la = _input->LA(1);
      while (_la == AGrEeParser::NL) {
        setState(350);
        match(AGrEeParser::NL);
        setState(355);
        _errHandler->sync(this);
        _la = _input->LA(1);
      }
      setState(356);
      implExpr();
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- OrExprContext ------------------------------------------------------------------

AGrEeParser::OrExprContext::OrExprContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

std::vector<AGrEeParser::AndExprContext *> AGrEeParser::OrExprContext::andExpr() {
  return getRuleContexts<AGrEeParser::AndExprContext>();
}

AGrEeParser::AndExprContext* AGrEeParser::OrExprContext::andExpr(size_t i) {
  return getRuleContext<AGrEeParser::AndExprContext>(i);
}

std::vector<tree::TerminalNode *> AGrEeParser::OrExprContext::OR() {
  return getTokens(AGrEeParser::OR);
}

tree::TerminalNode* AGrEeParser::OrExprContext::OR(size_t i) {
  return getToken(AGrEeParser::OR, i);
}

std::vector<tree::TerminalNode *> AGrEeParser::OrExprContext::LOR() {
  return getTokens(AGrEeParser::LOR);
}

tree::TerminalNode* AGrEeParser::OrExprContext::LOR(size_t i) {
  return getToken(AGrEeParser::LOR, i);
}

std::vector<tree::TerminalNode *> AGrEeParser::OrExprContext::TOR() {
  return getTokens(AGrEeParser::TOR);
}

tree::TerminalNode* AGrEeParser::OrExprContext::TOR(size_t i) {
  return getToken(AGrEeParser::TOR, i);
}

std::vector<AGrEeParser::SubContext *> AGrEeParser::OrExprContext::sub() {
  return getRuleContexts<AGrEeParser::SubContext>();
}

AGrEeParser::SubContext* AGrEeParser::OrExprContext::sub(size_t i) {
  return getRuleContext<AGrEeParser::SubContext>(i);
}

std::vector<tree::TerminalNode *> AGrEeParser::OrExprContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::OrExprContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}


size_t AGrEeParser::OrExprContext::getRuleIndex() const {
  return AGrEeParser::RuleOrExpr;
}

void AGrEeParser::OrExprContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterOrExpr(this);
}

void AGrEeParser::OrExprContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitOrExpr(this);
}


std::any AGrEeParser::OrExprContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitOrExpr(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::OrExprContext* AGrEeParser::orExpr() {
  OrExprContext *_localctx = _tracker.createInstance<OrExprContext>(_ctx, getState());
  enterRule(_localctx, 30, AGrEeParser::RuleOrExpr);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(359);
    andExpr();
    setState(373);
    _errHandler->sync(this);
    _la = _input->LA(1);
    while (((((_la - 65) & ~ 0x3fULL) == 0) &&
      ((1ULL << (_la - 65)) & 81) != 0)) {
      setState(360);
      _la = _input->LA(1);
      if (!(((((_la - 65) & ~ 0x3fULL) == 0) &&
        ((1ULL << (_la - 65)) & 81) != 0))) {
      _errHandler->recoverInline(this);
      }
      else {
        _errHandler->reportMatch(this);
        consume();
      }
      setState(362);
      _errHandler->sync(this);

      _la = _input->LA(1);
      if (_la == AGrEeParser::T__6) {
        setState(361);
        sub();
      }
      setState(367);
      _errHandler->sync(this);
      _la = _input->LA(1);
      while (_la == AGrEeParser::NL) {
        setState(364);
        match(AGrEeParser::NL);
        setState(369);
        _errHandler->sync(this);
        _la = _input->LA(1);
      }
      setState(370);
      andExpr();
      setState(375);
      _errHandler->sync(this);
      _la = _input->LA(1);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- AndExprContext ------------------------------------------------------------------

AGrEeParser::AndExprContext::AndExprContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

std::vector<AGrEeParser::CmpExprContext *> AGrEeParser::AndExprContext::cmpExpr() {
  return getRuleContexts<AGrEeParser::CmpExprContext>();
}

AGrEeParser::CmpExprContext* AGrEeParser::AndExprContext::cmpExpr(size_t i) {
  return getRuleContext<AGrEeParser::CmpExprContext>(i);
}

std::vector<tree::TerminalNode *> AGrEeParser::AndExprContext::AND() {
  return getTokens(AGrEeParser::AND);
}

tree::TerminalNode* AGrEeParser::AndExprContext::AND(size_t i) {
  return getToken(AGrEeParser::AND, i);
}

std::vector<tree::TerminalNode *> AGrEeParser::AndExprContext::LAND() {
  return getTokens(AGrEeParser::LAND);
}

tree::TerminalNode* AGrEeParser::AndExprContext::LAND(size_t i) {
  return getToken(AGrEeParser::LAND, i);
}

std::vector<tree::TerminalNode *> AGrEeParser::AndExprContext::TAND() {
  return getTokens(AGrEeParser::TAND);
}

tree::TerminalNode* AGrEeParser::AndExprContext::TAND(size_t i) {
  return getToken(AGrEeParser::TAND, i);
}

std::vector<AGrEeParser::SubContext *> AGrEeParser::AndExprContext::sub() {
  return getRuleContexts<AGrEeParser::SubContext>();
}

AGrEeParser::SubContext* AGrEeParser::AndExprContext::sub(size_t i) {
  return getRuleContext<AGrEeParser::SubContext>(i);
}

std::vector<tree::TerminalNode *> AGrEeParser::AndExprContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::AndExprContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}


size_t AGrEeParser::AndExprContext::getRuleIndex() const {
  return AGrEeParser::RuleAndExpr;
}

void AGrEeParser::AndExprContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterAndExpr(this);
}

void AGrEeParser::AndExprContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitAndExpr(this);
}


std::any AGrEeParser::AndExprContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitAndExpr(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::AndExprContext* AGrEeParser::andExpr() {
  AndExprContext *_localctx = _tracker.createInstance<AndExprContext>(_ctx, getState());
  enterRule(_localctx, 32, AGrEeParser::RuleAndExpr);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(376);
    cmpExpr();
    setState(390);
    _errHandler->sync(this);
    _la = _input->LA(1);
    while (((((_la - 64) & ~ 0x3fULL) == 0) &&
      ((1ULL << (_la - 64)) & 81) != 0)) {
      setState(377);
      _la = _input->LA(1);
      if (!(((((_la - 64) & ~ 0x3fULL) == 0) &&
        ((1ULL << (_la - 64)) & 81) != 0))) {
      _errHandler->recoverInline(this);
      }
      else {
        _errHandler->reportMatch(this);
        consume();
      }
      setState(379);
      _errHandler->sync(this);

      _la = _input->LA(1);
      if (_la == AGrEeParser::T__6) {
        setState(378);
        sub();
      }
      setState(384);
      _errHandler->sync(this);
      _la = _input->LA(1);
      while (_la == AGrEeParser::NL) {
        setState(381);
        match(AGrEeParser::NL);
        setState(386);
        _errHandler->sync(this);
        _la = _input->LA(1);
      }
      setState(387);
      cmpExpr();
      setState(392);
      _errHandler->sync(this);
      _la = _input->LA(1);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- CmpExprContext ------------------------------------------------------------------

AGrEeParser::CmpExprContext::CmpExprContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

std::vector<AGrEeParser::AddExprContext *> AGrEeParser::CmpExprContext::addExpr() {
  return getRuleContexts<AGrEeParser::AddExprContext>();
}

AGrEeParser::AddExprContext* AGrEeParser::CmpExprContext::addExpr(size_t i) {
  return getRuleContext<AGrEeParser::AddExprContext>(i);
}

AGrEeParser::CmpOpContext* AGrEeParser::CmpExprContext::cmpOp() {
  return getRuleContext<AGrEeParser::CmpOpContext>(0);
}

AGrEeParser::SubContext* AGrEeParser::CmpExprContext::sub() {
  return getRuleContext<AGrEeParser::SubContext>(0);
}


size_t AGrEeParser::CmpExprContext::getRuleIndex() const {
  return AGrEeParser::RuleCmpExpr;
}

void AGrEeParser::CmpExprContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterCmpExpr(this);
}

void AGrEeParser::CmpExprContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitCmpExpr(this);
}


std::any AGrEeParser::CmpExprContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitCmpExpr(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::CmpExprContext* AGrEeParser::cmpExpr() {
  CmpExprContext *_localctx = _tracker.createInstance<CmpExprContext>(_ctx, getState());
  enterRule(_localctx, 34, AGrEeParser::RuleCmpExpr);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(393);
    addExpr();
    setState(400);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (((((_la - 84) & ~ 0x3fULL) == 0) &&
      ((1ULL << (_la - 84)) & 63) != 0)) {
      setState(394);
      cmpOp();
      setState(396);
      _errHandler->sync(this);

      _la = _input->LA(1);
      if (_la == AGrEeParser::T__6) {
        setState(395);
        sub();
      }
      setState(398);
      addExpr();
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- AddExprContext ------------------------------------------------------------------

AGrEeParser::AddExprContext::AddExprContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

std::vector<AGrEeParser::MulExprContext *> AGrEeParser::AddExprContext::mulExpr() {
  return getRuleContexts<AGrEeParser::MulExprContext>();
}

AGrEeParser::MulExprContext* AGrEeParser::AddExprContext::mulExpr(size_t i) {
  return getRuleContext<AGrEeParser::MulExprContext>(i);
}

std::vector<tree::TerminalNode *> AGrEeParser::AddExprContext::PLUS() {
  return getTokens(AGrEeParser::PLUS);
}

tree::TerminalNode* AGrEeParser::AddExprContext::PLUS(size_t i) {
  return getToken(AGrEeParser::PLUS, i);
}

std::vector<tree::TerminalNode *> AGrEeParser::AddExprContext::MINUS() {
  return getTokens(AGrEeParser::MINUS);
}

tree::TerminalNode* AGrEeParser::AddExprContext::MINUS(size_t i) {
  return getToken(AGrEeParser::MINUS, i);
}

std::vector<tree::TerminalNode *> AGrEeParser::AddExprContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::AddExprContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}


size_t AGrEeParser::AddExprContext::getRuleIndex() const {
  return AGrEeParser::RuleAddExpr;
}

void AGrEeParser::AddExprContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterAddExpr(this);
}

void AGrEeParser::AddExprContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitAddExpr(this);
}


std::any AGrEeParser::AddExprContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitAddExpr(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::AddExprContext* AGrEeParser::addExpr() {
  AddExprContext *_localctx = _tracker.createInstance<AddExprContext>(_ctx, getState());
  enterRule(_localctx, 36, AGrEeParser::RuleAddExpr);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(402);
    mulExpr();
    setState(413);
    _errHandler->sync(this);
    _la = _input->LA(1);
    while (_la == AGrEeParser::PLUS

    || _la == AGrEeParser::MINUS) {
      setState(403);
      _la = _input->LA(1);
      if (!(_la == AGrEeParser::PLUS

      || _la == AGrEeParser::MINUS)) {
      _errHandler->recoverInline(this);
      }
      else {
        _errHandler->reportMatch(this);
        consume();
      }
      setState(407);
      _errHandler->sync(this);
      _la = _input->LA(1);
      while (_la == AGrEeParser::NL) {
        setState(404);
        match(AGrEeParser::NL);
        setState(409);
        _errHandler->sync(this);
        _la = _input->LA(1);
      }
      setState(410);
      mulExpr();
      setState(415);
      _errHandler->sync(this);
      _la = _input->LA(1);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- MulExprContext ------------------------------------------------------------------

AGrEeParser::MulExprContext::MulExprContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

std::vector<AGrEeParser::ProdExprContext *> AGrEeParser::MulExprContext::prodExpr() {
  return getRuleContexts<AGrEeParser::ProdExprContext>();
}

AGrEeParser::ProdExprContext* AGrEeParser::MulExprContext::prodExpr(size_t i) {
  return getRuleContext<AGrEeParser::ProdExprContext>(i);
}

std::vector<tree::TerminalNode *> AGrEeParser::MulExprContext::ODOT() {
  return getTokens(AGrEeParser::ODOT);
}

tree::TerminalNode* AGrEeParser::MulExprContext::ODOT(size_t i) {
  return getToken(AGrEeParser::ODOT, i);
}

std::vector<tree::TerminalNode *> AGrEeParser::MulExprContext::CDOT() {
  return getTokens(AGrEeParser::CDOT);
}

tree::TerminalNode* AGrEeParser::MulExprContext::CDOT(size_t i) {
  return getToken(AGrEeParser::CDOT, i);
}

std::vector<tree::TerminalNode *> AGrEeParser::MulExprContext::DIV() {
  return getTokens(AGrEeParser::DIV);
}

tree::TerminalNode* AGrEeParser::MulExprContext::DIV(size_t i) {
  return getToken(AGrEeParser::DIV, i);
}

std::vector<tree::TerminalNode *> AGrEeParser::MulExprContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::MulExprContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}


size_t AGrEeParser::MulExprContext::getRuleIndex() const {
  return AGrEeParser::RuleMulExpr;
}

void AGrEeParser::MulExprContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterMulExpr(this);
}

void AGrEeParser::MulExprContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitMulExpr(this);
}


std::any AGrEeParser::MulExprContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitMulExpr(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::MulExprContext* AGrEeParser::mulExpr() {
  MulExprContext *_localctx = _tracker.createInstance<MulExprContext>(_ctx, getState());
  enterRule(_localctx, 38, AGrEeParser::RuleMulExpr);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(416);
    prodExpr();
    setState(427);
    _errHandler->sync(this);
    _la = _input->LA(1);
    while (((((_la - 72) & ~ 0x3fULL) == 0) &&
      ((1ULL << (_la - 72)) & 7) != 0)) {
      setState(417);
      _la = _input->LA(1);
      if (!(((((_la - 72) & ~ 0x3fULL) == 0) &&
        ((1ULL << (_la - 72)) & 7) != 0))) {
      _errHandler->recoverInline(this);
      }
      else {
        _errHandler->reportMatch(this);
        consume();
      }
      setState(421);
      _errHandler->sync(this);
      _la = _input->LA(1);
      while (_la == AGrEeParser::NL) {
        setState(418);
        match(AGrEeParser::NL);
        setState(423);
        _errHandler->sync(this);
        _la = _input->LA(1);
      }
      setState(424);
      prodExpr();
      setState(429);
      _errHandler->sync(this);
      _la = _input->LA(1);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- ProdExprContext ------------------------------------------------------------------

AGrEeParser::ProdExprContext::ProdExprContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

std::vector<AGrEeParser::UnaryExprContext *> AGrEeParser::ProdExprContext::unaryExpr() {
  return getRuleContexts<AGrEeParser::UnaryExprContext>();
}

AGrEeParser::UnaryExprContext* AGrEeParser::ProdExprContext::unaryExpr(size_t i) {
  return getRuleContext<AGrEeParser::UnaryExprContext>(i);
}


size_t AGrEeParser::ProdExprContext::getRuleIndex() const {
  return AGrEeParser::RuleProdExpr;
}

void AGrEeParser::ProdExprContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterProdExpr(this);
}

void AGrEeParser::ProdExprContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitProdExpr(this);
}


std::any AGrEeParser::ProdExprContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitProdExpr(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::ProdExprContext* AGrEeParser::prodExpr() {
  ProdExprContext *_localctx = _tracker.createInstance<ProdExprContext>(_ctx, getState());
  enterRule(_localctx, 40, AGrEeParser::RuleProdExpr);

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    size_t alt;
    enterOuterAlt(_localctx, 1);
    setState(431); 
    _errHandler->sync(this);
    alt = 1;
    do {
      switch (alt) {
        case 1: {
              setState(430);
              unaryExpr();
              break;
            }

      default:
        throw NoViableAltException(this);
      }
      setState(433); 
      _errHandler->sync(this);
      alt = getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 57, _ctx);
    } while (alt != 2 && alt != atn::ATN::INVALID_ALT_NUMBER);
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- UnaryExprContext ------------------------------------------------------------------

AGrEeParser::UnaryExprContext::UnaryExprContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}


size_t AGrEeParser::UnaryExprContext::getRuleIndex() const {
  return AGrEeParser::RuleUnaryExpr;
}

void AGrEeParser::UnaryExprContext::copyFrom(UnaryExprContext *ctx) {
  ParserRuleContext::copyFrom(ctx);
}

//----------------- NegContext ------------------------------------------------------------------

tree::TerminalNode* AGrEeParser::NegContext::MINUS() {
  return getToken(AGrEeParser::MINUS, 0);
}

AGrEeParser::UnaryExprContext* AGrEeParser::NegContext::unaryExpr() {
  return getRuleContext<AGrEeParser::UnaryExprContext>(0);
}

AGrEeParser::NegContext::NegContext(UnaryExprContext *ctx) { copyFrom(ctx); }

void AGrEeParser::NegContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterNeg(this);
}
void AGrEeParser::NegContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitNeg(this);
}

std::any AGrEeParser::NegContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitNeg(this);
  else
    return visitor->visitChildren(this);
}
//----------------- NotContext ------------------------------------------------------------------

tree::TerminalNode* AGrEeParser::NotContext::NOT() {
  return getToken(AGrEeParser::NOT, 0);
}

AGrEeParser::UnaryExprContext* AGrEeParser::NotContext::unaryExpr() {
  return getRuleContext<AGrEeParser::UnaryExprContext>(0);
}

AGrEeParser::NotContext::NotContext(UnaryExprContext *ctx) { copyFrom(ctx); }

void AGrEeParser::NotContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterNot(this);
}
void AGrEeParser::NotContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitNot(this);
}

std::any AGrEeParser::NotContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitNot(this);
  else
    return visitor->visitChildren(this);
}
//----------------- ReduceContext ------------------------------------------------------------------

AGrEeParser::ReducerContext* AGrEeParser::ReduceContext::reducer() {
  return getRuleContext<AGrEeParser::ReducerContext>(0);
}

AGrEeParser::ProdExprContext* AGrEeParser::ReduceContext::prodExpr() {
  return getRuleContext<AGrEeParser::ProdExprContext>(0);
}

AGrEeParser::AxesContext* AGrEeParser::ReduceContext::axes() {
  return getRuleContext<AGrEeParser::AxesContext>(0);
}

AGrEeParser::ReduceContext::ReduceContext(UnaryExprContext *ctx) { copyFrom(ctx); }

void AGrEeParser::ReduceContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterReduce(this);
}
void AGrEeParser::ReduceContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitReduce(this);
}

std::any AGrEeParser::ReduceContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitReduce(this);
  else
    return visitor->visitChildren(this);
}
//----------------- PowerContext ------------------------------------------------------------------

AGrEeParser::PowExprContext* AGrEeParser::PowerContext::powExpr() {
  return getRuleContext<AGrEeParser::PowExprContext>(0);
}

AGrEeParser::PowerContext::PowerContext(UnaryExprContext *ctx) { copyFrom(ctx); }

void AGrEeParser::PowerContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterPower(this);
}
void AGrEeParser::PowerContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitPower(this);
}

std::any AGrEeParser::PowerContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitPower(this);
  else
    return visitor->visitChildren(this);
}
AGrEeParser::UnaryExprContext* AGrEeParser::unaryExpr() {
  UnaryExprContext *_localctx = _tracker.createInstance<UnaryExprContext>(_ctx, getState());
  enterRule(_localctx, 42, AGrEeParser::RuleUnaryExpr);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    setState(446);
    _errHandler->sync(this);
    switch (_input->LA(1)) {
      case AGrEeParser::MINUS: {
        _localctx = _tracker.createInstance<AGrEeParser::NegContext>(_localctx);
        enterOuterAlt(_localctx, 1);
        setState(435);
        match(AGrEeParser::MINUS);
        setState(436);
        unaryExpr();
        break;
      }

      case AGrEeParser::NOT: {
        _localctx = _tracker.createInstance<AGrEeParser::NotContext>(_localctx);
        enterOuterAlt(_localctx, 2);
        setState(437);
        match(AGrEeParser::NOT);
        setState(438);
        unaryExpr();
        break;
      }

      case AGrEeParser::MAX:
      case AGrEeParser::MIN:
      case AGrEeParser::SUM:
      case AGrEeParser::PROD:
      case AGrEeParser::FORALL:
      case AGrEeParser::EXISTS: {
        _localctx = _tracker.createInstance<AGrEeParser::ReduceContext>(_localctx);
        enterOuterAlt(_localctx, 3);
        setState(439);
        reducer();
        setState(441);
        _errHandler->sync(this);

        _la = _input->LA(1);
        if (_la == AGrEeParser::T__6) {
          setState(440);
          axes();
        }
        setState(443);
        prodExpr();
        break;
      }

      case AGrEeParser::T__2:
      case AGrEeParser::T__10:
      case AGrEeParser::WITH:
      case AGrEeParser::SEED:
      case AGrEeParser::SCALE:
      case AGrEeParser::GRADLESS:
      case AGrEeParser::TOL:
      case AGrEeParser::FOR:
      case AGrEeParser::STEPS:
      case AGrEeParser::DO:
      case AGrEeParser::THROW:
      case AGrEeParser::LOGGING:
      case AGrEeParser::EVERY:
      case AGrEeParser::NORM:
      case AGrEeParser::CLIP:
      case AGrEeParser::CONTRIBUTION:
      case AGrEeParser::NODE:
      case AGrEeParser::OFF:
      case AGrEeParser::INF:
      case AGrEeParser::SQRT:
      case AGrEeParser::LN:
      case AGrEeParser::LOG2:
      case AGrEeParser::LOG10:
      case AGrEeParser::TANH:
      case AGrEeParser::BAR:
      case AGrEeParser::FLOAT:
      case AGrEeParser::INT:
      case AGrEeParser::ID: {
        _localctx = _tracker.createInstance<AGrEeParser::PowerContext>(_localctx);
        enterOuterAlt(_localctx, 4);
        setState(445);
        powExpr();
        break;
      }

    default:
      throw NoViableAltException(this);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- ReducerContext ------------------------------------------------------------------

AGrEeParser::ReducerContext::ReducerContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

tree::TerminalNode* AGrEeParser::ReducerContext::SUM() {
  return getToken(AGrEeParser::SUM, 0);
}

tree::TerminalNode* AGrEeParser::ReducerContext::PROD() {
  return getToken(AGrEeParser::PROD, 0);
}

tree::TerminalNode* AGrEeParser::ReducerContext::MAX() {
  return getToken(AGrEeParser::MAX, 0);
}

tree::TerminalNode* AGrEeParser::ReducerContext::MIN() {
  return getToken(AGrEeParser::MIN, 0);
}

tree::TerminalNode* AGrEeParser::ReducerContext::FORALL() {
  return getToken(AGrEeParser::FORALL, 0);
}

tree::TerminalNode* AGrEeParser::ReducerContext::EXISTS() {
  return getToken(AGrEeParser::EXISTS, 0);
}


size_t AGrEeParser::ReducerContext::getRuleIndex() const {
  return AGrEeParser::RuleReducer;
}

void AGrEeParser::ReducerContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterReducer(this);
}

void AGrEeParser::ReducerContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitReducer(this);
}


std::any AGrEeParser::ReducerContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitReducer(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::ReducerContext* AGrEeParser::reducer() {
  ReducerContext *_localctx = _tracker.createInstance<ReducerContext>(_ctx, getState());
  enterRule(_localctx, 44, AGrEeParser::RuleReducer);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(448);
    _la = _input->LA(1);
    if (!((((_la & ~ 0x3fULL) == 0) &&
      ((1ULL << _la) & -1152914907537080320) != 0))) {
    _errHandler->recoverInline(this);
    }
    else {
      _errHandler->reportMatch(this);
      consume();
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- AxesContext ------------------------------------------------------------------

AGrEeParser::AxesContext::AxesContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

AGrEeParser::IdentContext* AGrEeParser::AxesContext::ident() {
  return getRuleContext<AGrEeParser::IdentContext>(0);
}

tree::TerminalNode* AGrEeParser::AxesContext::INT() {
  return getToken(AGrEeParser::INT, 0);
}

std::vector<AGrEeParser::AxisContext *> AGrEeParser::AxesContext::axis() {
  return getRuleContexts<AGrEeParser::AxisContext>();
}

AGrEeParser::AxisContext* AGrEeParser::AxesContext::axis(size_t i) {
  return getRuleContext<AGrEeParser::AxisContext>(i);
}


size_t AGrEeParser::AxesContext::getRuleIndex() const {
  return AGrEeParser::RuleAxes;
}

void AGrEeParser::AxesContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterAxes(this);
}

void AGrEeParser::AxesContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitAxes(this);
}


std::any AGrEeParser::AxesContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitAxes(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::AxesContext* AGrEeParser::axes() {
  AxesContext *_localctx = _tracker.createInstance<AxesContext>(_ctx, getState());
  enterRule(_localctx, 46, AGrEeParser::RuleAxes);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(450);
    match(AGrEeParser::T__6);
    setState(464);
    _errHandler->sync(this);
    switch (_input->LA(1)) {
      case AGrEeParser::WITH:
      case AGrEeParser::SEED:
      case AGrEeParser::SCALE:
      case AGrEeParser::GRADLESS:
      case AGrEeParser::TOL:
      case AGrEeParser::FOR:
      case AGrEeParser::STEPS:
      case AGrEeParser::DO:
      case AGrEeParser::THROW:
      case AGrEeParser::LOGGING:
      case AGrEeParser::EVERY:
      case AGrEeParser::NORM:
      case AGrEeParser::CLIP:
      case AGrEeParser::CONTRIBUTION:
      case AGrEeParser::NODE:
      case AGrEeParser::OFF:
      case AGrEeParser::INF:
      case AGrEeParser::ID: {
        setState(451);
        ident();
        break;
      }

      case AGrEeParser::INT: {
        setState(452);
        match(AGrEeParser::INT);
        break;
      }

      case AGrEeParser::T__7: {
        setState(453);
        match(AGrEeParser::T__7);
        setState(454);
        axis();
        setState(459);
        _errHandler->sync(this);
        _la = _input->LA(1);
        while (_la == AGrEeParser::T__3) {
          setState(455);
          match(AGrEeParser::T__3);
          setState(456);
          axis();
          setState(461);
          _errHandler->sync(this);
          _la = _input->LA(1);
        }
        setState(462);
        match(AGrEeParser::T__8);
        break;
      }

    default:
      throw NoViableAltException(this);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- AxisContext ------------------------------------------------------------------

AGrEeParser::AxisContext::AxisContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

AGrEeParser::IdentContext* AGrEeParser::AxisContext::ident() {
  return getRuleContext<AGrEeParser::IdentContext>(0);
}

tree::TerminalNode* AGrEeParser::AxisContext::INT() {
  return getToken(AGrEeParser::INT, 0);
}


size_t AGrEeParser::AxisContext::getRuleIndex() const {
  return AGrEeParser::RuleAxis;
}

void AGrEeParser::AxisContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterAxis(this);
}

void AGrEeParser::AxisContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitAxis(this);
}


std::any AGrEeParser::AxisContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitAxis(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::AxisContext* AGrEeParser::axis() {
  AxisContext *_localctx = _tracker.createInstance<AxisContext>(_ctx, getState());
  enterRule(_localctx, 48, AGrEeParser::RuleAxis);

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    setState(468);
    _errHandler->sync(this);
    switch (_input->LA(1)) {
      case AGrEeParser::WITH:
      case AGrEeParser::SEED:
      case AGrEeParser::SCALE:
      case AGrEeParser::GRADLESS:
      case AGrEeParser::TOL:
      case AGrEeParser::FOR:
      case AGrEeParser::STEPS:
      case AGrEeParser::DO:
      case AGrEeParser::THROW:
      case AGrEeParser::LOGGING:
      case AGrEeParser::EVERY:
      case AGrEeParser::NORM:
      case AGrEeParser::CLIP:
      case AGrEeParser::CONTRIBUTION:
      case AGrEeParser::NODE:
      case AGrEeParser::OFF:
      case AGrEeParser::INF:
      case AGrEeParser::ID: {
        enterOuterAlt(_localctx, 1);
        setState(466);
        ident();
        break;
      }

      case AGrEeParser::INT: {
        enterOuterAlt(_localctx, 2);
        setState(467);
        match(AGrEeParser::INT);
        break;
      }

    default:
      throw NoViableAltException(this);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- PowExprContext ------------------------------------------------------------------

AGrEeParser::PowExprContext::PowExprContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

AGrEeParser::PostfixContext* AGrEeParser::PowExprContext::postfix() {
  return getRuleContext<AGrEeParser::PostfixContext>(0);
}

tree::TerminalNode* AGrEeParser::PowExprContext::SUP2() {
  return getToken(AGrEeParser::SUP2, 0);
}

AGrEeParser::PowArgContext* AGrEeParser::PowExprContext::powArg() {
  return getRuleContext<AGrEeParser::PowArgContext>(0);
}


size_t AGrEeParser::PowExprContext::getRuleIndex() const {
  return AGrEeParser::RulePowExpr;
}

void AGrEeParser::PowExprContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterPowExpr(this);
}

void AGrEeParser::PowExprContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitPowExpr(this);
}


std::any AGrEeParser::PowExprContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitPowExpr(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::PowExprContext* AGrEeParser::powExpr() {
  PowExprContext *_localctx = _tracker.createInstance<PowExprContext>(_ctx, getState());
  enterRule(_localctx, 50, AGrEeParser::RulePowExpr);

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(470);
    postfix();
    setState(474);
    _errHandler->sync(this);
    switch (_input->LA(1)) {
      case AGrEeParser::SUP2: {
        setState(471);
        match(AGrEeParser::SUP2);
        break;
      }

      case AGrEeParser::T__9: {
        setState(472);
        match(AGrEeParser::T__9);
        setState(473);
        powArg();
        break;
      }

      case AGrEeParser::T__1:
      case AGrEeParser::T__2:
      case AGrEeParser::T__3:
      case AGrEeParser::T__4:
      case AGrEeParser::T__8:
      case AGrEeParser::T__10:
      case AGrEeParser::T__11:
      case AGrEeParser::THEN:
      case AGrEeParser::ELSE:
      case AGrEeParser::MAX:
      case AGrEeParser::MIN:
      case AGrEeParser::WITH:
      case AGrEeParser::SEED:
      case AGrEeParser::SCALE:
      case AGrEeParser::GRADLESS:
      case AGrEeParser::TOL:
      case AGrEeParser::FOR:
      case AGrEeParser::STEPS:
      case AGrEeParser::DO:
      case AGrEeParser::THROW:
      case AGrEeParser::LOGGING:
      case AGrEeParser::EVERY:
      case AGrEeParser::NORM:
      case AGrEeParser::CLIP:
      case AGrEeParser::CONTRIBUTION:
      case AGrEeParser::NODE:
      case AGrEeParser::OFF:
      case AGrEeParser::INF:
      case AGrEeParser::SUM:
      case AGrEeParser::PROD:
      case AGrEeParser::FORALL:
      case AGrEeParser::EXISTS:
      case AGrEeParser::AND:
      case AGrEeParser::OR:
      case AGrEeParser::NOT:
      case AGrEeParser::IMPL:
      case AGrEeParser::TAND:
      case AGrEeParser::TOR:
      case AGrEeParser::LAND:
      case AGrEeParser::LOR:
      case AGrEeParser::ODOT:
      case AGrEeParser::CDOT:
      case AGrEeParser::DIV:
      case AGrEeParser::PLUS:
      case AGrEeParser::MINUS:
      case AGrEeParser::SQRT:
      case AGrEeParser::LN:
      case AGrEeParser::LOG2:
      case AGrEeParser::LOG10:
      case AGrEeParser::TANH:
      case AGrEeParser::BAR:
      case AGrEeParser::GE:
      case AGrEeParser::LE:
      case AGrEeParser::NE:
      case AGrEeParser::EQ:
      case AGrEeParser::GT:
      case AGrEeParser::LT:
      case AGrEeParser::FLOAT:
      case AGrEeParser::INT:
      case AGrEeParser::ID:
      case AGrEeParser::NL: {
        break;
      }

    default:
      break;
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- PowArgContext ------------------------------------------------------------------

AGrEeParser::PowArgContext::PowArgContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

tree::TerminalNode* AGrEeParser::PowArgContext::INT() {
  return getToken(AGrEeParser::INT, 0);
}

tree::TerminalNode* AGrEeParser::PowArgContext::FLOAT() {
  return getToken(AGrEeParser::FLOAT, 0);
}

AGrEeParser::IdentContext* AGrEeParser::PowArgContext::ident() {
  return getRuleContext<AGrEeParser::IdentContext>(0);
}

AGrEeParser::ExprContext* AGrEeParser::PowArgContext::expr() {
  return getRuleContext<AGrEeParser::ExprContext>(0);
}


size_t AGrEeParser::PowArgContext::getRuleIndex() const {
  return AGrEeParser::RulePowArg;
}

void AGrEeParser::PowArgContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterPowArg(this);
}

void AGrEeParser::PowArgContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitPowArg(this);
}


std::any AGrEeParser::PowArgContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitPowArg(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::PowArgContext* AGrEeParser::powArg() {
  PowArgContext *_localctx = _tracker.createInstance<PowArgContext>(_ctx, getState());
  enterRule(_localctx, 52, AGrEeParser::RulePowArg);

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    setState(483);
    _errHandler->sync(this);
    switch (_input->LA(1)) {
      case AGrEeParser::INT: {
        enterOuterAlt(_localctx, 1);
        setState(476);
        match(AGrEeParser::INT);
        break;
      }

      case AGrEeParser::FLOAT: {
        enterOuterAlt(_localctx, 2);
        setState(477);
        match(AGrEeParser::FLOAT);
        break;
      }

      case AGrEeParser::WITH:
      case AGrEeParser::SEED:
      case AGrEeParser::SCALE:
      case AGrEeParser::GRADLESS:
      case AGrEeParser::TOL:
      case AGrEeParser::FOR:
      case AGrEeParser::STEPS:
      case AGrEeParser::DO:
      case AGrEeParser::THROW:
      case AGrEeParser::LOGGING:
      case AGrEeParser::EVERY:
      case AGrEeParser::NORM:
      case AGrEeParser::CLIP:
      case AGrEeParser::CONTRIBUTION:
      case AGrEeParser::NODE:
      case AGrEeParser::OFF:
      case AGrEeParser::INF:
      case AGrEeParser::ID: {
        enterOuterAlt(_localctx, 3);
        setState(478);
        ident();
        break;
      }

      case AGrEeParser::T__7: {
        enterOuterAlt(_localctx, 4);
        setState(479);
        match(AGrEeParser::T__7);
        setState(480);
        expr();
        setState(481);
        match(AGrEeParser::T__8);
        break;
      }

    default:
      throw NoViableAltException(this);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- PostfixContext ------------------------------------------------------------------

AGrEeParser::PostfixContext::PostfixContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

AGrEeParser::AtomContext* AGrEeParser::PostfixContext::atom() {
  return getRuleContext<AGrEeParser::AtomContext>(0);
}

std::vector<AGrEeParser::IndexListContext *> AGrEeParser::PostfixContext::indexList() {
  return getRuleContexts<AGrEeParser::IndexListContext>();
}

AGrEeParser::IndexListContext* AGrEeParser::PostfixContext::indexList(size_t i) {
  return getRuleContext<AGrEeParser::IndexListContext>(i);
}


size_t AGrEeParser::PostfixContext::getRuleIndex() const {
  return AGrEeParser::RulePostfix;
}

void AGrEeParser::PostfixContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterPostfix(this);
}

void AGrEeParser::PostfixContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitPostfix(this);
}


std::any AGrEeParser::PostfixContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitPostfix(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::PostfixContext* AGrEeParser::postfix() {
  PostfixContext *_localctx = _tracker.createInstance<PostfixContext>(_ctx, getState());
  enterRule(_localctx, 54, AGrEeParser::RulePostfix);

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    size_t alt;
    enterOuterAlt(_localctx, 1);
    setState(485);
    atom();
    setState(492);
    _errHandler->sync(this);
    alt = getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 65, _ctx);
    while (alt != 2 && alt != atn::ATN::INVALID_ALT_NUMBER) {
      if (alt == 1) {
        setState(486);
        match(AGrEeParser::T__2);
        setState(487);
        indexList();
        setState(488);
        match(AGrEeParser::T__4); 
      }
      setState(494);
      _errHandler->sync(this);
      alt = getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 65, _ctx);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- IndexListContext ------------------------------------------------------------------

AGrEeParser::IndexListContext::IndexListContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

std::vector<AGrEeParser::IndexItemContext *> AGrEeParser::IndexListContext::indexItem() {
  return getRuleContexts<AGrEeParser::IndexItemContext>();
}

AGrEeParser::IndexItemContext* AGrEeParser::IndexListContext::indexItem(size_t i) {
  return getRuleContext<AGrEeParser::IndexItemContext>(i);
}

AGrEeParser::SliceSpecContext* AGrEeParser::IndexListContext::sliceSpec() {
  return getRuleContext<AGrEeParser::SliceSpecContext>(0);
}


size_t AGrEeParser::IndexListContext::getRuleIndex() const {
  return AGrEeParser::RuleIndexList;
}

void AGrEeParser::IndexListContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterIndexList(this);
}

void AGrEeParser::IndexListContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitIndexList(this);
}


std::any AGrEeParser::IndexListContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitIndexList(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::IndexListContext* AGrEeParser::indexList() {
  IndexListContext *_localctx = _tracker.createInstance<IndexListContext>(_ctx, getState());
  enterRule(_localctx, 56, AGrEeParser::RuleIndexList);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(495);
    indexItem();
    setState(500);
    _errHandler->sync(this);
    _la = _input->LA(1);
    while (_la == AGrEeParser::T__3) {
      setState(496);
      match(AGrEeParser::T__3);
      setState(497);
      indexItem();
      setState(502);
      _errHandler->sync(this);
      _la = _input->LA(1);
    }
    setState(505);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (_la == AGrEeParser::T__1) {
      setState(503);
      match(AGrEeParser::T__1);
      setState(504);
      sliceSpec();
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- IndexItemContext ------------------------------------------------------------------

AGrEeParser::IndexItemContext::IndexItemContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

AGrEeParser::IdentContext* AGrEeParser::IndexItemContext::ident() {
  return getRuleContext<AGrEeParser::IdentContext>(0);
}

tree::TerminalNode* AGrEeParser::IndexItemContext::INT() {
  return getToken(AGrEeParser::INT, 0);
}

tree::TerminalNode* AGrEeParser::IndexItemContext::PLUS() {
  return getToken(AGrEeParser::PLUS, 0);
}

tree::TerminalNode* AGrEeParser::IndexItemContext::MINUS() {
  return getToken(AGrEeParser::MINUS, 0);
}


size_t AGrEeParser::IndexItemContext::getRuleIndex() const {
  return AGrEeParser::RuleIndexItem;
}

void AGrEeParser::IndexItemContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterIndexItem(this);
}

void AGrEeParser::IndexItemContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitIndexItem(this);
}


std::any AGrEeParser::IndexItemContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitIndexItem(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::IndexItemContext* AGrEeParser::indexItem() {
  IndexItemContext *_localctx = _tracker.createInstance<IndexItemContext>(_ctx, getState());
  enterRule(_localctx, 58, AGrEeParser::RuleIndexItem);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    setState(513);
    _errHandler->sync(this);
    switch (_input->LA(1)) {
      case AGrEeParser::WITH:
      case AGrEeParser::SEED:
      case AGrEeParser::SCALE:
      case AGrEeParser::GRADLESS:
      case AGrEeParser::TOL:
      case AGrEeParser::FOR:
      case AGrEeParser::STEPS:
      case AGrEeParser::DO:
      case AGrEeParser::THROW:
      case AGrEeParser::LOGGING:
      case AGrEeParser::EVERY:
      case AGrEeParser::NORM:
      case AGrEeParser::CLIP:
      case AGrEeParser::CONTRIBUTION:
      case AGrEeParser::NODE:
      case AGrEeParser::OFF:
      case AGrEeParser::INF:
      case AGrEeParser::ID: {
        enterOuterAlt(_localctx, 1);
        setState(507);
        ident();
        setState(510);
        _errHandler->sync(this);

        _la = _input->LA(1);
        if (_la == AGrEeParser::PLUS

        || _la == AGrEeParser::MINUS) {
          setState(508);
          _la = _input->LA(1);
          if (!(_la == AGrEeParser::PLUS

          || _la == AGrEeParser::MINUS)) {
          _errHandler->recoverInline(this);
          }
          else {
            _errHandler->reportMatch(this);
            consume();
          }
          setState(509);
          match(AGrEeParser::INT);
        }
        break;
      }

      case AGrEeParser::INT: {
        enterOuterAlt(_localctx, 2);
        setState(512);
        match(AGrEeParser::INT);
        break;
      }

    default:
      throw NoViableAltException(this);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- SliceSpecContext ------------------------------------------------------------------

AGrEeParser::SliceSpecContext::SliceSpecContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

std::vector<tree::TerminalNode *> AGrEeParser::SliceSpecContext::INT() {
  return getTokens(AGrEeParser::INT);
}

tree::TerminalNode* AGrEeParser::SliceSpecContext::INT(size_t i) {
  return getToken(AGrEeParser::INT, i);
}


size_t AGrEeParser::SliceSpecContext::getRuleIndex() const {
  return AGrEeParser::RuleSliceSpec;
}

void AGrEeParser::SliceSpecContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterSliceSpec(this);
}

void AGrEeParser::SliceSpecContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitSliceSpec(this);
}


std::any AGrEeParser::SliceSpecContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitSliceSpec(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::SliceSpecContext* AGrEeParser::sliceSpec() {
  SliceSpecContext *_localctx = _tracker.createInstance<SliceSpecContext>(_ctx, getState());
  enterRule(_localctx, 60, AGrEeParser::RuleSliceSpec);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(516);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (_la == AGrEeParser::INT) {
      setState(515);
      match(AGrEeParser::INT);
    }
    setState(518);
    match(AGrEeParser::T__0);
    setState(520);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (_la == AGrEeParser::INT) {
      setState(519);
      match(AGrEeParser::INT);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- AtomContext ------------------------------------------------------------------

AGrEeParser::AtomContext::AtomContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}


size_t AGrEeParser::AtomContext::getRuleIndex() const {
  return AGrEeParser::RuleAtom;
}

void AGrEeParser::AtomContext::copyFrom(AtomContext *ctx) {
  ParserRuleContext::copyFrom(ctx);
}

//----------------- NumContext ------------------------------------------------------------------

AGrEeParser::NumberContext* AGrEeParser::NumContext::number() {
  return getRuleContext<AGrEeParser::NumberContext>(0);
}

AGrEeParser::NumContext::NumContext(AtomContext *ctx) { copyFrom(ctx); }

void AGrEeParser::NumContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterNum(this);
}
void AGrEeParser::NumContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitNum(this);
}

std::any AGrEeParser::NumContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitNum(this);
  else
    return visitor->visitChildren(this);
}
//----------------- CallContext ------------------------------------------------------------------

AGrEeParser::IdentContext* AGrEeParser::CallContext::ident() {
  return getRuleContext<AGrEeParser::IdentContext>(0);
}

std::vector<tree::TerminalNode *> AGrEeParser::CallContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::CallContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}

AGrEeParser::CallArgsContext* AGrEeParser::CallContext::callArgs() {
  return getRuleContext<AGrEeParser::CallArgsContext>(0);
}

AGrEeParser::CallContext::CallContext(AtomContext *ctx) { copyFrom(ctx); }

void AGrEeParser::CallContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterCall(this);
}
void AGrEeParser::CallContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitCall(this);
}

std::any AGrEeParser::CallContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitCall(this);
  else
    return visitor->visitChildren(this);
}
//----------------- NameContext ------------------------------------------------------------------

AGrEeParser::IdentContext* AGrEeParser::NameContext::ident() {
  return getRuleContext<AGrEeParser::IdentContext>(0);
}

AGrEeParser::NameContext::NameContext(AtomContext *ctx) { copyFrom(ctx); }

void AGrEeParser::NameContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterName(this);
}
void AGrEeParser::NameContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitName(this);
}

std::any AGrEeParser::NameContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitName(this);
  else
    return visitor->visitChildren(this);
}
//----------------- MathFnContext ------------------------------------------------------------------

AGrEeParser::FnContext* AGrEeParser::MathFnContext::fn() {
  return getRuleContext<AGrEeParser::FnContext>(0);
}

AGrEeParser::AtomContext* AGrEeParser::MathFnContext::atom() {
  return getRuleContext<AGrEeParser::AtomContext>(0);
}

AGrEeParser::MathFnContext::MathFnContext(AtomContext *ctx) { copyFrom(ctx); }

void AGrEeParser::MathFnContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterMathFn(this);
}
void AGrEeParser::MathFnContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitMathFn(this);
}

std::any AGrEeParser::MathFnContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitMathFn(this);
  else
    return visitor->visitChildren(this);
}
//----------------- SqrtContext ------------------------------------------------------------------

tree::TerminalNode* AGrEeParser::SqrtContext::SQRT() {
  return getToken(AGrEeParser::SQRT, 0);
}

AGrEeParser::AtomContext* AGrEeParser::SqrtContext::atom() {
  return getRuleContext<AGrEeParser::AtomContext>(0);
}

AGrEeParser::ExprContext* AGrEeParser::SqrtContext::expr() {
  return getRuleContext<AGrEeParser::ExprContext>(0);
}

AGrEeParser::SqrtContext::SqrtContext(AtomContext *ctx) { copyFrom(ctx); }

void AGrEeParser::SqrtContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterSqrt(this);
}
void AGrEeParser::SqrtContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitSqrt(this);
}

std::any AGrEeParser::SqrtContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitSqrt(this);
  else
    return visitor->visitChildren(this);
}
//----------------- AbsContext ------------------------------------------------------------------

std::vector<tree::TerminalNode *> AGrEeParser::AbsContext::BAR() {
  return getTokens(AGrEeParser::BAR);
}

tree::TerminalNode* AGrEeParser::AbsContext::BAR(size_t i) {
  return getToken(AGrEeParser::BAR, i);
}

AGrEeParser::ExprContext* AGrEeParser::AbsContext::expr() {
  return getRuleContext<AGrEeParser::ExprContext>(0);
}

std::vector<tree::TerminalNode *> AGrEeParser::AbsContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::AbsContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}

AGrEeParser::AbsContext::AbsContext(AtomContext *ctx) { copyFrom(ctx); }

void AGrEeParser::AbsContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterAbs(this);
}
void AGrEeParser::AbsContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitAbs(this);
}

std::any AGrEeParser::AbsContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitAbs(this);
  else
    return visitor->visitChildren(this);
}
//----------------- ParenContext ------------------------------------------------------------------

AGrEeParser::ExprContext* AGrEeParser::ParenContext::expr() {
  return getRuleContext<AGrEeParser::ExprContext>(0);
}

std::vector<tree::TerminalNode *> AGrEeParser::ParenContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::ParenContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}

AGrEeParser::ParenContext::ParenContext(AtomContext *ctx) { copyFrom(ctx); }

void AGrEeParser::ParenContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterParen(this);
}
void AGrEeParser::ParenContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitParen(this);
}

std::any AGrEeParser::ParenContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitParen(this);
  else
    return visitor->visitChildren(this);
}
//----------------- ClipBracketContext ------------------------------------------------------------------

AGrEeParser::ExprContext* AGrEeParser::ClipBracketContext::expr() {
  return getRuleContext<AGrEeParser::ExprContext>(0);
}

std::vector<AGrEeParser::SignedNumContext *> AGrEeParser::ClipBracketContext::signedNum() {
  return getRuleContexts<AGrEeParser::SignedNumContext>();
}

AGrEeParser::SignedNumContext* AGrEeParser::ClipBracketContext::signedNum(size_t i) {
  return getRuleContext<AGrEeParser::SignedNumContext>(i);
}

AGrEeParser::ClipBracketContext::ClipBracketContext(AtomContext *ctx) { copyFrom(ctx); }

void AGrEeParser::ClipBracketContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterClipBracket(this);
}
void AGrEeParser::ClipBracketContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitClipBracket(this);
}

std::any AGrEeParser::ClipBracketContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitClipBracket(this);
  else
    return visitor->visitChildren(this);
}
AGrEeParser::AtomContext* AGrEeParser::atom() {
  AtomContext *_localctx = _tracker.createInstance<AtomContext>(_ctx, getState());
  enterRule(_localctx, 62, AGrEeParser::RuleAtom);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    size_t alt;
    setState(597);
    _errHandler->sync(this);
    switch (getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 79, _ctx)) {
    case 1: {
      _localctx = _tracker.createInstance<AGrEeParser::NumContext>(_localctx);
      enterOuterAlt(_localctx, 1);
      setState(522);
      number();
      break;
    }

    case 2: {
      _localctx = _tracker.createInstance<AGrEeParser::CallContext>(_localctx);
      enterOuterAlt(_localctx, 2);
      setState(523);
      ident();
      setState(524);
      match(AGrEeParser::T__10);
      setState(528);
      _errHandler->sync(this);
      alt = getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 72, _ctx);
      while (alt != 2 && alt != atn::ATN::INVALID_ALT_NUMBER) {
        if (alt == 1) {
          setState(525);
          match(AGrEeParser::NL); 
        }
        setState(530);
        _errHandler->sync(this);
        alt = getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 72, _ctx);
      }
      setState(532);
      _errHandler->sync(this);

      _la = _input->LA(1);
      if ((((_la & ~ 0x3fULL) == 0) &&
        ((1ULL << _la) & -2196875769844) != 0) || ((((_la - 66) & ~ 0x3fULL) == 0) &&
        ((1ULL << (_la - 66)) & 469957633) != 0)) {
        setState(531);
        callArgs();
      }
      setState(537);
      _errHandler->sync(this);
      _la = _input->LA(1);
      while (_la == AGrEeParser::NL) {
        setState(534);
        match(AGrEeParser::NL);
        setState(539);
        _errHandler->sync(this);
        _la = _input->LA(1);
      }
      setState(540);
      match(AGrEeParser::T__11);
      break;
    }

    case 3: {
      _localctx = _tracker.createInstance<AGrEeParser::NameContext>(_localctx);
      enterOuterAlt(_localctx, 3);
      setState(542);
      ident();
      break;
    }

    case 4: {
      _localctx = _tracker.createInstance<AGrEeParser::MathFnContext>(_localctx);
      enterOuterAlt(_localctx, 4);
      setState(543);
      fn();
      setState(544);
      atom();
      break;
    }

    case 5: {
      _localctx = _tracker.createInstance<AGrEeParser::SqrtContext>(_localctx);
      enterOuterAlt(_localctx, 5);
      setState(546);
      match(AGrEeParser::SQRT);
      setState(547);
      atom();
      break;
    }

    case 6: {
      _localctx = _tracker.createInstance<AGrEeParser::SqrtContext>(_localctx);
      enterOuterAlt(_localctx, 6);
      setState(548);
      match(AGrEeParser::SQRT);
      setState(549);
      match(AGrEeParser::T__7);
      setState(550);
      expr();
      setState(551);
      match(AGrEeParser::T__8);
      break;
    }

    case 7: {
      _localctx = _tracker.createInstance<AGrEeParser::AbsContext>(_localctx);
      enterOuterAlt(_localctx, 7);
      setState(553);
      match(AGrEeParser::BAR);
      setState(557);
      _errHandler->sync(this);
      _la = _input->LA(1);
      while (_la == AGrEeParser::NL) {
        setState(554);
        match(AGrEeParser::NL);
        setState(559);
        _errHandler->sync(this);
        _la = _input->LA(1);
      }
      setState(560);
      expr();
      setState(564);
      _errHandler->sync(this);
      _la = _input->LA(1);
      while (_la == AGrEeParser::NL) {
        setState(561);
        match(AGrEeParser::NL);
        setState(566);
        _errHandler->sync(this);
        _la = _input->LA(1);
      }
      setState(567);
      match(AGrEeParser::BAR);
      break;
    }

    case 8: {
      _localctx = _tracker.createInstance<AGrEeParser::ParenContext>(_localctx);
      enterOuterAlt(_localctx, 8);
      setState(569);
      match(AGrEeParser::T__10);
      setState(573);
      _errHandler->sync(this);
      _la = _input->LA(1);
      while (_la == AGrEeParser::NL) {
        setState(570);
        match(AGrEeParser::NL);
        setState(575);
        _errHandler->sync(this);
        _la = _input->LA(1);
      }
      setState(576);
      expr();
      setState(580);
      _errHandler->sync(this);
      _la = _input->LA(1);
      while (_la == AGrEeParser::NL) {
        setState(577);
        match(AGrEeParser::NL);
        setState(582);
        _errHandler->sync(this);
        _la = _input->LA(1);
      }
      setState(583);
      match(AGrEeParser::T__11);
      break;
    }

    case 9: {
      _localctx = _tracker.createInstance<AGrEeParser::ClipBracketContext>(_localctx);
      enterOuterAlt(_localctx, 9);
      setState(585);
      match(AGrEeParser::T__2);
      setState(586);
      expr();
      setState(587);
      match(AGrEeParser::T__4);
      setState(588);
      match(AGrEeParser::T__6);
      setState(589);
      match(AGrEeParser::T__7);
      setState(590);
      signedNum();
      setState(591);
      match(AGrEeParser::T__8);
      setState(592);
      match(AGrEeParser::T__9);
      setState(593);
      match(AGrEeParser::T__7);
      setState(594);
      signedNum();
      setState(595);
      match(AGrEeParser::T__8);
      break;
    }

    default:
      break;
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- FnContext ------------------------------------------------------------------

AGrEeParser::FnContext::FnContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

tree::TerminalNode* AGrEeParser::FnContext::LN() {
  return getToken(AGrEeParser::LN, 0);
}

tree::TerminalNode* AGrEeParser::FnContext::LOG2() {
  return getToken(AGrEeParser::LOG2, 0);
}

tree::TerminalNode* AGrEeParser::FnContext::LOG10() {
  return getToken(AGrEeParser::LOG10, 0);
}

tree::TerminalNode* AGrEeParser::FnContext::TANH() {
  return getToken(AGrEeParser::TANH, 0);
}


size_t AGrEeParser::FnContext::getRuleIndex() const {
  return AGrEeParser::RuleFn;
}

void AGrEeParser::FnContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterFn(this);
}

void AGrEeParser::FnContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitFn(this);
}


std::any AGrEeParser::FnContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitFn(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::FnContext* AGrEeParser::fn() {
  FnContext *_localctx = _tracker.createInstance<FnContext>(_ctx, getState());
  enterRule(_localctx, 64, AGrEeParser::RuleFn);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(599);
    _la = _input->LA(1);
    if (!(((((_la - 78) & ~ 0x3fULL) == 0) &&
      ((1ULL << (_la - 78)) & 15) != 0))) {
    _errHandler->recoverInline(this);
    }
    else {
      _errHandler->reportMatch(this);
      consume();
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- CallArgsContext ------------------------------------------------------------------

AGrEeParser::CallArgsContext::CallArgsContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

AGrEeParser::ExprListContext* AGrEeParser::CallArgsContext::exprList() {
  return getRuleContext<AGrEeParser::ExprListContext>(0);
}

AGrEeParser::ParamListContext* AGrEeParser::CallArgsContext::paramList() {
  return getRuleContext<AGrEeParser::ParamListContext>(0);
}


size_t AGrEeParser::CallArgsContext::getRuleIndex() const {
  return AGrEeParser::RuleCallArgs;
}

void AGrEeParser::CallArgsContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterCallArgs(this);
}

void AGrEeParser::CallArgsContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitCallArgs(this);
}


std::any AGrEeParser::CallArgsContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitCallArgs(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::CallArgsContext* AGrEeParser::callArgs() {
  CallArgsContext *_localctx = _tracker.createInstance<CallArgsContext>(_ctx, getState());
  enterRule(_localctx, 66, AGrEeParser::RuleCallArgs);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    setState(612);
    _errHandler->sync(this);
    switch (_input->LA(1)) {
      case AGrEeParser::T__2:
      case AGrEeParser::T__10:
      case AGrEeParser::IF:
      case AGrEeParser::MAX:
      case AGrEeParser::MIN:
      case AGrEeParser::WITH:
      case AGrEeParser::SEED:
      case AGrEeParser::SCALE:
      case AGrEeParser::GRADLESS:
      case AGrEeParser::TOL:
      case AGrEeParser::FOR:
      case AGrEeParser::STEPS:
      case AGrEeParser::DO:
      case AGrEeParser::THROW:
      case AGrEeParser::LOGGING:
      case AGrEeParser::EVERY:
      case AGrEeParser::NORM:
      case AGrEeParser::CLIP:
      case AGrEeParser::CONTRIBUTION:
      case AGrEeParser::NODE:
      case AGrEeParser::OFF:
      case AGrEeParser::INF:
      case AGrEeParser::SUM:
      case AGrEeParser::PROD:
      case AGrEeParser::FORALL:
      case AGrEeParser::EXISTS:
      case AGrEeParser::NOT:
      case AGrEeParser::MINUS:
      case AGrEeParser::SQRT:
      case AGrEeParser::LN:
      case AGrEeParser::LOG2:
      case AGrEeParser::LOG10:
      case AGrEeParser::TANH:
      case AGrEeParser::BAR:
      case AGrEeParser::FLOAT:
      case AGrEeParser::INT:
      case AGrEeParser::ID: {
        enterOuterAlt(_localctx, 1);
        setState(601);
        exprList();
        setState(606);
        _errHandler->sync(this);

        _la = _input->LA(1);
        if (_la == AGrEeParser::T__1) {
          setState(602);
          match(AGrEeParser::T__1);
          setState(604);
          _errHandler->sync(this);

          _la = _input->LA(1);
          if (((((_la - 43) & ~ 0x3fULL) == 0) &&
            ((1ULL << (_la - 43)) & 2251799813816319) != 0)) {
            setState(603);
            paramList();
          }
        }
        break;
      }

      case AGrEeParser::T__1: {
        enterOuterAlt(_localctx, 2);
        setState(608);
        match(AGrEeParser::T__1);
        setState(610);
        _errHandler->sync(this);

        _la = _input->LA(1);
        if (((((_la - 43) & ~ 0x3fULL) == 0) &&
          ((1ULL << (_la - 43)) & 2251799813816319) != 0)) {
          setState(609);
          paramList();
        }
        break;
      }

    default:
      throw NoViableAltException(this);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- ExprListContext ------------------------------------------------------------------

AGrEeParser::ExprListContext::ExprListContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

std::vector<AGrEeParser::ExprContext *> AGrEeParser::ExprListContext::expr() {
  return getRuleContexts<AGrEeParser::ExprContext>();
}

AGrEeParser::ExprContext* AGrEeParser::ExprListContext::expr(size_t i) {
  return getRuleContext<AGrEeParser::ExprContext>(i);
}

std::vector<tree::TerminalNode *> AGrEeParser::ExprListContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::ExprListContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}


size_t AGrEeParser::ExprListContext::getRuleIndex() const {
  return AGrEeParser::RuleExprList;
}

void AGrEeParser::ExprListContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterExprList(this);
}

void AGrEeParser::ExprListContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitExprList(this);
}


std::any AGrEeParser::ExprListContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitExprList(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::ExprListContext* AGrEeParser::exprList() {
  ExprListContext *_localctx = _tracker.createInstance<ExprListContext>(_ctx, getState());
  enterRule(_localctx, 68, AGrEeParser::RuleExprList);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(614);
    expr();
    setState(625);
    _errHandler->sync(this);
    _la = _input->LA(1);
    while (_la == AGrEeParser::T__3) {
      setState(615);
      match(AGrEeParser::T__3);
      setState(619);
      _errHandler->sync(this);
      _la = _input->LA(1);
      while (_la == AGrEeParser::NL) {
        setState(616);
        match(AGrEeParser::NL);
        setState(621);
        _errHandler->sync(this);
        _la = _input->LA(1);
      }
      setState(622);
      expr();
      setState(627);
      _errHandler->sync(this);
      _la = _input->LA(1);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- ParamListContext ------------------------------------------------------------------

AGrEeParser::ParamListContext::ParamListContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

std::vector<AGrEeParser::ParamContext *> AGrEeParser::ParamListContext::param() {
  return getRuleContexts<AGrEeParser::ParamContext>();
}

AGrEeParser::ParamContext* AGrEeParser::ParamListContext::param(size_t i) {
  return getRuleContext<AGrEeParser::ParamContext>(i);
}

std::vector<tree::TerminalNode *> AGrEeParser::ParamListContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::ParamListContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}


size_t AGrEeParser::ParamListContext::getRuleIndex() const {
  return AGrEeParser::RuleParamList;
}

void AGrEeParser::ParamListContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterParamList(this);
}

void AGrEeParser::ParamListContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitParamList(this);
}


std::any AGrEeParser::ParamListContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitParamList(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::ParamListContext* AGrEeParser::paramList() {
  ParamListContext *_localctx = _tracker.createInstance<ParamListContext>(_ctx, getState());
  enterRule(_localctx, 70, AGrEeParser::RuleParamList);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(628);
    param();
    setState(639);
    _errHandler->sync(this);
    _la = _input->LA(1);
    while (_la == AGrEeParser::T__3) {
      setState(629);
      match(AGrEeParser::T__3);
      setState(633);
      _errHandler->sync(this);
      _la = _input->LA(1);
      while (_la == AGrEeParser::NL) {
        setState(630);
        match(AGrEeParser::NL);
        setState(635);
        _errHandler->sync(this);
        _la = _input->LA(1);
      }
      setState(636);
      param();
      setState(641);
      _errHandler->sync(this);
      _la = _input->LA(1);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- ParamContext ------------------------------------------------------------------

AGrEeParser::ParamContext::ParamContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

AGrEeParser::ParamValueContext* AGrEeParser::ParamContext::paramValue() {
  return getRuleContext<AGrEeParser::ParamValueContext>(0);
}

AGrEeParser::IdentContext* AGrEeParser::ParamContext::ident() {
  return getRuleContext<AGrEeParser::IdentContext>(0);
}


size_t AGrEeParser::ParamContext::getRuleIndex() const {
  return AGrEeParser::RuleParam;
}

void AGrEeParser::ParamContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterParam(this);
}

void AGrEeParser::ParamContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitParam(this);
}


std::any AGrEeParser::ParamContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitParam(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::ParamContext* AGrEeParser::param() {
  ParamContext *_localctx = _tracker.createInstance<ParamContext>(_ctx, getState());
  enterRule(_localctx, 72, AGrEeParser::RuleParam);

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(642);
    antlrcpp::downCast<ParamContext *>(_localctx)->name = ident();
    setState(643);
    match(AGrEeParser::T__12);
    setState(644);
    paramValue();
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- ParamValueContext ------------------------------------------------------------------

AGrEeParser::ParamValueContext::ParamValueContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

std::vector<AGrEeParser::SignedNumContext *> AGrEeParser::ParamValueContext::signedNum() {
  return getRuleContexts<AGrEeParser::SignedNumContext>();
}

AGrEeParser::SignedNumContext* AGrEeParser::ParamValueContext::signedNum(size_t i) {
  return getRuleContext<AGrEeParser::SignedNumContext>(i);
}

tree::TerminalNode* AGrEeParser::ParamValueContext::STRING() {
  return getToken(AGrEeParser::STRING, 0);
}

AGrEeParser::IdentContext* AGrEeParser::ParamValueContext::ident() {
  return getRuleContext<AGrEeParser::IdentContext>(0);
}

tree::TerminalNode* AGrEeParser::ParamValueContext::TRUE() {
  return getToken(AGrEeParser::TRUE, 0);
}

tree::TerminalNode* AGrEeParser::ParamValueContext::FALSE() {
  return getToken(AGrEeParser::FALSE, 0);
}

AGrEeParser::CmpOpContext* AGrEeParser::ParamValueContext::cmpOp() {
  return getRuleContext<AGrEeParser::CmpOpContext>(0);
}


size_t AGrEeParser::ParamValueContext::getRuleIndex() const {
  return AGrEeParser::RuleParamValue;
}

void AGrEeParser::ParamValueContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterParamValue(this);
}

void AGrEeParser::ParamValueContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitParamValue(this);
}


std::any AGrEeParser::ParamValueContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitParamValue(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::ParamValueContext* AGrEeParser::paramValue() {
  ParamValueContext *_localctx = _tracker.createInstance<ParamValueContext>(_ctx, getState());
  enterRule(_localctx, 74, AGrEeParser::RuleParamValue);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    setState(664);
    _errHandler->sync(this);
    switch (_input->LA(1)) {
      case AGrEeParser::MINUS:
      case AGrEeParser::FLOAT:
      case AGrEeParser::INT: {
        enterOuterAlt(_localctx, 1);
        setState(646);
        signedNum();
        break;
      }

      case AGrEeParser::STRING: {
        enterOuterAlt(_localctx, 2);
        setState(647);
        match(AGrEeParser::STRING);
        break;
      }

      case AGrEeParser::WITH:
      case AGrEeParser::SEED:
      case AGrEeParser::SCALE:
      case AGrEeParser::GRADLESS:
      case AGrEeParser::TOL:
      case AGrEeParser::FOR:
      case AGrEeParser::STEPS:
      case AGrEeParser::DO:
      case AGrEeParser::THROW:
      case AGrEeParser::LOGGING:
      case AGrEeParser::EVERY:
      case AGrEeParser::NORM:
      case AGrEeParser::CLIP:
      case AGrEeParser::CONTRIBUTION:
      case AGrEeParser::NODE:
      case AGrEeParser::OFF:
      case AGrEeParser::INF:
      case AGrEeParser::ID: {
        enterOuterAlt(_localctx, 3);
        setState(648);
        ident();
        break;
      }

      case AGrEeParser::TRUE: {
        enterOuterAlt(_localctx, 4);
        setState(649);
        match(AGrEeParser::TRUE);
        break;
      }

      case AGrEeParser::FALSE: {
        enterOuterAlt(_localctx, 5);
        setState(650);
        match(AGrEeParser::FALSE);
        break;
      }

      case AGrEeParser::T__2: {
        enterOuterAlt(_localctx, 6);
        setState(651);
        match(AGrEeParser::T__2);
        setState(660);
        _errHandler->sync(this);

        _la = _input->LA(1);
        if (((((_la - 76) & ~ 0x3fULL) == 0) &&
          ((1ULL << (_la - 76)) & 196609) != 0)) {
          setState(652);
          signedNum();
          setState(657);
          _errHandler->sync(this);
          _la = _input->LA(1);
          while (_la == AGrEeParser::T__3) {
            setState(653);
            match(AGrEeParser::T__3);
            setState(654);
            signedNum();
            setState(659);
            _errHandler->sync(this);
            _la = _input->LA(1);
          }
        }
        setState(662);
        match(AGrEeParser::T__4);
        break;
      }

      case AGrEeParser::GE:
      case AGrEeParser::LE:
      case AGrEeParser::NE:
      case AGrEeParser::EQ:
      case AGrEeParser::GT:
      case AGrEeParser::LT: {
        enterOuterAlt(_localctx, 7);
        setState(663);
        cmpOp();
        break;
      }

    default:
      throw NoViableAltException(this);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- CmpOpContext ------------------------------------------------------------------

AGrEeParser::CmpOpContext::CmpOpContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

tree::TerminalNode* AGrEeParser::CmpOpContext::GT() {
  return getToken(AGrEeParser::GT, 0);
}

tree::TerminalNode* AGrEeParser::CmpOpContext::GE() {
  return getToken(AGrEeParser::GE, 0);
}

tree::TerminalNode* AGrEeParser::CmpOpContext::LT() {
  return getToken(AGrEeParser::LT, 0);
}

tree::TerminalNode* AGrEeParser::CmpOpContext::LE() {
  return getToken(AGrEeParser::LE, 0);
}

tree::TerminalNode* AGrEeParser::CmpOpContext::EQ() {
  return getToken(AGrEeParser::EQ, 0);
}

tree::TerminalNode* AGrEeParser::CmpOpContext::NE() {
  return getToken(AGrEeParser::NE, 0);
}


size_t AGrEeParser::CmpOpContext::getRuleIndex() const {
  return AGrEeParser::RuleCmpOp;
}

void AGrEeParser::CmpOpContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterCmpOp(this);
}

void AGrEeParser::CmpOpContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitCmpOp(this);
}


std::any AGrEeParser::CmpOpContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitCmpOp(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::CmpOpContext* AGrEeParser::cmpOp() {
  CmpOpContext *_localctx = _tracker.createInstance<CmpOpContext>(_ctx, getState());
  enterRule(_localctx, 76, AGrEeParser::RuleCmpOp);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(666);
    _la = _input->LA(1);
    if (!(((((_la - 84) & ~ 0x3fULL) == 0) &&
      ((1ULL << (_la - 84)) & 63) != 0))) {
    _errHandler->recoverInline(this);
    }
    else {
      _errHandler->reportMatch(this);
      consume();
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- SubContext ------------------------------------------------------------------

AGrEeParser::SubContext::SubContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

AGrEeParser::IdentContext* AGrEeParser::SubContext::ident() {
  return getRuleContext<AGrEeParser::IdentContext>(0);
}

AGrEeParser::NumberContext* AGrEeParser::SubContext::number() {
  return getRuleContext<AGrEeParser::NumberContext>(0);
}


size_t AGrEeParser::SubContext::getRuleIndex() const {
  return AGrEeParser::RuleSub;
}

void AGrEeParser::SubContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterSub(this);
}

void AGrEeParser::SubContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitSub(this);
}


std::any AGrEeParser::SubContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitSub(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::SubContext* AGrEeParser::sub() {
  SubContext *_localctx = _tracker.createInstance<SubContext>(_ctx, getState());
  enterRule(_localctx, 78, AGrEeParser::RuleSub);

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(668);
    match(AGrEeParser::T__6);
    setState(678);
    _errHandler->sync(this);
    switch (_input->LA(1)) {
      case AGrEeParser::WITH:
      case AGrEeParser::SEED:
      case AGrEeParser::SCALE:
      case AGrEeParser::GRADLESS:
      case AGrEeParser::TOL:
      case AGrEeParser::FOR:
      case AGrEeParser::STEPS:
      case AGrEeParser::DO:
      case AGrEeParser::THROW:
      case AGrEeParser::LOGGING:
      case AGrEeParser::EVERY:
      case AGrEeParser::NORM:
      case AGrEeParser::CLIP:
      case AGrEeParser::CONTRIBUTION:
      case AGrEeParser::NODE:
      case AGrEeParser::OFF:
      case AGrEeParser::INF:
      case AGrEeParser::ID: {
        setState(669);
        ident();
        break;
      }

      case AGrEeParser::FLOAT:
      case AGrEeParser::INT: {
        setState(670);
        number();
        break;
      }

      case AGrEeParser::T__7: {
        setState(671);
        match(AGrEeParser::T__7);
        setState(674);
        _errHandler->sync(this);
        switch (_input->LA(1)) {
          case AGrEeParser::WITH:
          case AGrEeParser::SEED:
          case AGrEeParser::SCALE:
          case AGrEeParser::GRADLESS:
          case AGrEeParser::TOL:
          case AGrEeParser::FOR:
          case AGrEeParser::STEPS:
          case AGrEeParser::DO:
          case AGrEeParser::THROW:
          case AGrEeParser::LOGGING:
          case AGrEeParser::EVERY:
          case AGrEeParser::NORM:
          case AGrEeParser::CLIP:
          case AGrEeParser::CONTRIBUTION:
          case AGrEeParser::NODE:
          case AGrEeParser::OFF:
          case AGrEeParser::INF:
          case AGrEeParser::ID: {
            setState(672);
            ident();
            break;
          }

          case AGrEeParser::FLOAT:
          case AGrEeParser::INT: {
            setState(673);
            number();
            break;
          }

        default:
          throw NoViableAltException(this);
        }
        setState(676);
        match(AGrEeParser::T__8);
        break;
      }

    default:
      throw NoViableAltException(this);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- SignedNumContext ------------------------------------------------------------------

AGrEeParser::SignedNumContext::SignedNumContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

AGrEeParser::NumberContext* AGrEeParser::SignedNumContext::number() {
  return getRuleContext<AGrEeParser::NumberContext>(0);
}

tree::TerminalNode* AGrEeParser::SignedNumContext::MINUS() {
  return getToken(AGrEeParser::MINUS, 0);
}


size_t AGrEeParser::SignedNumContext::getRuleIndex() const {
  return AGrEeParser::RuleSignedNum;
}

void AGrEeParser::SignedNumContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterSignedNum(this);
}

void AGrEeParser::SignedNumContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitSignedNum(this);
}


std::any AGrEeParser::SignedNumContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitSignedNum(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::SignedNumContext* AGrEeParser::signedNum() {
  SignedNumContext *_localctx = _tracker.createInstance<SignedNumContext>(_ctx, getState());
  enterRule(_localctx, 80, AGrEeParser::RuleSignedNum);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(681);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (_la == AGrEeParser::MINUS) {
      setState(680);
      match(AGrEeParser::MINUS);
    }
    setState(683);
    number();
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- NumberContext ------------------------------------------------------------------

AGrEeParser::NumberContext::NumberContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

tree::TerminalNode* AGrEeParser::NumberContext::INT() {
  return getToken(AGrEeParser::INT, 0);
}

tree::TerminalNode* AGrEeParser::NumberContext::FLOAT() {
  return getToken(AGrEeParser::FLOAT, 0);
}


size_t AGrEeParser::NumberContext::getRuleIndex() const {
  return AGrEeParser::RuleNumber;
}

void AGrEeParser::NumberContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterNumber(this);
}

void AGrEeParser::NumberContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitNumber(this);
}


std::any AGrEeParser::NumberContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitNumber(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::NumberContext* AGrEeParser::number() {
  NumberContext *_localctx = _tracker.createInstance<NumberContext>(_ctx, getState());
  enterRule(_localctx, 82, AGrEeParser::RuleNumber);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(685);
    _la = _input->LA(1);
    if (!(_la == AGrEeParser::FLOAT

    || _la == AGrEeParser::INT)) {
    _errHandler->recoverInline(this);
    }
    else {
      _errHandler->reportMatch(this);
      consume();
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- OutSecContext ------------------------------------------------------------------

AGrEeParser::OutSecContext::OutSecContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

tree::TerminalNode* AGrEeParser::OutSecContext::OUT() {
  return getToken(AGrEeParser::OUT, 0);
}

std::vector<tree::TerminalNode *> AGrEeParser::OutSecContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::OutSecContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}

std::vector<AGrEeParser::OutItemContext *> AGrEeParser::OutSecContext::outItem() {
  return getRuleContexts<AGrEeParser::OutItemContext>();
}

AGrEeParser::OutItemContext* AGrEeParser::OutSecContext::outItem(size_t i) {
  return getRuleContext<AGrEeParser::OutItemContext>(i);
}


size_t AGrEeParser::OutSecContext::getRuleIndex() const {
  return AGrEeParser::RuleOutSec;
}

void AGrEeParser::OutSecContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterOutSec(this);
}

void AGrEeParser::OutSecContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitOutSec(this);
}


std::any AGrEeParser::OutSecContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitOutSec(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::OutSecContext* AGrEeParser::outSec() {
  OutSecContext *_localctx = _tracker.createInstance<OutSecContext>(_ctx, getState());
  enterRule(_localctx, 84, AGrEeParser::RuleOutSec);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(687);
    match(AGrEeParser::OUT);
    setState(688);
    match(AGrEeParser::T__0);
    setState(692);
    _errHandler->sync(this);
    _la = _input->LA(1);
    while (_la == AGrEeParser::NL) {
      setState(689);
      match(AGrEeParser::NL);
      setState(694);
      _errHandler->sync(this);
      _la = _input->LA(1);
    }
    setState(696); 
    _errHandler->sync(this);
    _la = _input->LA(1);
    do {
      setState(695);
      outItem();
      setState(698); 
      _errHandler->sync(this);
      _la = _input->LA(1);
    } while (((((_la - 34) & ~ 0x3fULL) == 0) &&
      ((1ULL << (_la - 34)) & 1152921504673955335) != 0));
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- OutItemContext ------------------------------------------------------------------

AGrEeParser::OutItemContext::OutItemContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

AGrEeParser::IdentContext* AGrEeParser::OutItemContext::ident() {
  return getRuleContext<AGrEeParser::IdentContext>(0);
}

AGrEeParser::TensorListContext* AGrEeParser::OutItemContext::tensorList() {
  return getRuleContext<AGrEeParser::TensorListContext>(0);
}

std::vector<tree::TerminalNode *> AGrEeParser::OutItemContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::OutItemContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}

AGrEeParser::OptParamsContext* AGrEeParser::OutItemContext::optParams() {
  return getRuleContext<AGrEeParser::OptParamsContext>(0);
}

tree::TerminalNode* AGrEeParser::OutItemContext::DENSE() {
  return getToken(AGrEeParser::DENSE, 0);
}

tree::TerminalNode* AGrEeParser::OutItemContext::COO() {
  return getToken(AGrEeParser::COO, 0);
}

tree::TerminalNode* AGrEeParser::OutItemContext::STREAM() {
  return getToken(AGrEeParser::STREAM, 0);
}


size_t AGrEeParser::OutItemContext::getRuleIndex() const {
  return AGrEeParser::RuleOutItem;
}

void AGrEeParser::OutItemContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterOutItem(this);
}

void AGrEeParser::OutItemContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitOutItem(this);
}


std::any AGrEeParser::OutItemContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitOutItem(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::OutItemContext* AGrEeParser::outItem() {
  OutItemContext *_localctx = _tracker.createInstance<OutItemContext>(_ctx, getState());
  enterRule(_localctx, 86, AGrEeParser::RuleOutItem);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    setState(735);
    _errHandler->sync(this);
    switch (getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 102, _ctx)) {
    case 1: {
      enterOuterAlt(_localctx, 1);
      setState(701);
      _errHandler->sync(this);

      _la = _input->LA(1);
      if ((((_la & ~ 0x3fULL) == 0) &&
        ((1ULL << _la) & 120259084288) != 0)) {
        setState(700);
        _la = _input->LA(1);
        if (!((((_la & ~ 0x3fULL) == 0) &&
          ((1ULL << _la) & 120259084288) != 0))) {
        _errHandler->recoverInline(this);
        }
        else {
          _errHandler->reportMatch(this);
          consume();
        }
      }
      setState(703);
      ident();
      setState(704);
      match(AGrEeParser::T__10);
      setState(708);
      _errHandler->sync(this);
      _la = _input->LA(1);
      while (_la == AGrEeParser::NL) {
        setState(705);
        match(AGrEeParser::NL);
        setState(710);
        _errHandler->sync(this);
        _la = _input->LA(1);
      }
      setState(711);
      tensorList();
      setState(715);
      _errHandler->sync(this);
      _la = _input->LA(1);
      while (_la == AGrEeParser::NL) {
        setState(712);
        match(AGrEeParser::NL);
        setState(717);
        _errHandler->sync(this);
        _la = _input->LA(1);
      }
      setState(718);
      match(AGrEeParser::T__11);
      setState(720);
      _errHandler->sync(this);

      _la = _input->LA(1);
      if (_la == AGrEeParser::T__7) {
        setState(719);
        optParams();
      }
      setState(725);
      _errHandler->sync(this);
      _la = _input->LA(1);
      while (_la == AGrEeParser::NL) {
        setState(722);
        match(AGrEeParser::NL);
        setState(727);
        _errHandler->sync(this);
        _la = _input->LA(1);
      }
      break;
    }

    case 2: {
      enterOuterAlt(_localctx, 2);
      setState(728);
      ident();
      setState(732);
      _errHandler->sync(this);
      _la = _input->LA(1);
      while (_la == AGrEeParser::NL) {
        setState(729);
        match(AGrEeParser::NL);
        setState(734);
        _errHandler->sync(this);
        _la = _input->LA(1);
      }
      break;
    }

    default:
      break;
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- TensorListContext ------------------------------------------------------------------

AGrEeParser::TensorListContext::TensorListContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

std::vector<AGrEeParser::IdentContext *> AGrEeParser::TensorListContext::ident() {
  return getRuleContexts<AGrEeParser::IdentContext>();
}

AGrEeParser::IdentContext* AGrEeParser::TensorListContext::ident(size_t i) {
  return getRuleContext<AGrEeParser::IdentContext>(i);
}

std::vector<tree::TerminalNode *> AGrEeParser::TensorListContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::TensorListContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}


size_t AGrEeParser::TensorListContext::getRuleIndex() const {
  return AGrEeParser::RuleTensorList;
}

void AGrEeParser::TensorListContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterTensorList(this);
}

void AGrEeParser::TensorListContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitTensorList(this);
}


std::any AGrEeParser::TensorListContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitTensorList(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::TensorListContext* AGrEeParser::tensorList() {
  TensorListContext *_localctx = _tracker.createInstance<TensorListContext>(_ctx, getState());
  enterRule(_localctx, 88, AGrEeParser::RuleTensorList);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(737);
    ident();
    setState(748);
    _errHandler->sync(this);
    _la = _input->LA(1);
    while (_la == AGrEeParser::T__3) {
      setState(738);
      match(AGrEeParser::T__3);
      setState(742);
      _errHandler->sync(this);
      _la = _input->LA(1);
      while (_la == AGrEeParser::NL) {
        setState(739);
        match(AGrEeParser::NL);
        setState(744);
        _errHandler->sync(this);
        _la = _input->LA(1);
      }
      setState(745);
      ident();
      setState(750);
      _errHandler->sync(this);
      _la = _input->LA(1);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- OptParamsContext ------------------------------------------------------------------

AGrEeParser::OptParamsContext::OptParamsContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

std::vector<tree::TerminalNode *> AGrEeParser::OptParamsContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::OptParamsContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}

std::vector<AGrEeParser::OptParamContext *> AGrEeParser::OptParamsContext::optParam() {
  return getRuleContexts<AGrEeParser::OptParamContext>();
}

AGrEeParser::OptParamContext* AGrEeParser::OptParamsContext::optParam(size_t i) {
  return getRuleContext<AGrEeParser::OptParamContext>(i);
}


size_t AGrEeParser::OptParamsContext::getRuleIndex() const {
  return AGrEeParser::RuleOptParams;
}

void AGrEeParser::OptParamsContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterOptParams(this);
}

void AGrEeParser::OptParamsContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitOptParams(this);
}


std::any AGrEeParser::OptParamsContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitOptParams(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::OptParamsContext* AGrEeParser::optParams() {
  OptParamsContext *_localctx = _tracker.createInstance<OptParamsContext>(_ctx, getState());
  enterRule(_localctx, 90, AGrEeParser::RuleOptParams);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    size_t alt;
    enterOuterAlt(_localctx, 1);
    setState(751);
    match(AGrEeParser::T__7);
    setState(755);
    _errHandler->sync(this);
    alt = getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 105, _ctx);
    while (alt != 2 && alt != atn::ATN::INVALID_ALT_NUMBER) {
      if (alt == 1) {
        setState(752);
        match(AGrEeParser::NL); 
      }
      setState(757);
      _errHandler->sync(this);
      alt = getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 105, _ctx);
    }
    setState(772);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (((((_la - 43) & ~ 0x3fULL) == 0) &&
      ((1ULL << (_la - 43)) & 2251799813816319) != 0)) {
      setState(758);
      optParam();
      setState(769);
      _errHandler->sync(this);
      _la = _input->LA(1);
      while (_la == AGrEeParser::T__3) {
        setState(759);
        match(AGrEeParser::T__3);
        setState(763);
        _errHandler->sync(this);
        _la = _input->LA(1);
        while (_la == AGrEeParser::NL) {
          setState(760);
          match(AGrEeParser::NL);
          setState(765);
          _errHandler->sync(this);
          _la = _input->LA(1);
        }
        setState(766);
        optParam();
        setState(771);
        _errHandler->sync(this);
        _la = _input->LA(1);
      }
    }
    setState(777);
    _errHandler->sync(this);
    _la = _input->LA(1);
    while (_la == AGrEeParser::NL) {
      setState(774);
      match(AGrEeParser::NL);
      setState(779);
      _errHandler->sync(this);
      _la = _input->LA(1);
    }
    setState(780);
    match(AGrEeParser::T__8);
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- OptParamContext ------------------------------------------------------------------

AGrEeParser::OptParamContext::OptParamContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

AGrEeParser::SignedNumContext* AGrEeParser::OptParamContext::signedNum() {
  return getRuleContext<AGrEeParser::SignedNumContext>(0);
}

AGrEeParser::IdentContext* AGrEeParser::OptParamContext::ident() {
  return getRuleContext<AGrEeParser::IdentContext>(0);
}


size_t AGrEeParser::OptParamContext::getRuleIndex() const {
  return AGrEeParser::RuleOptParam;
}

void AGrEeParser::OptParamContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterOptParam(this);
}

void AGrEeParser::OptParamContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitOptParam(this);
}


std::any AGrEeParser::OptParamContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitOptParam(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::OptParamContext* AGrEeParser::optParam() {
  OptParamContext *_localctx = _tracker.createInstance<OptParamContext>(_ctx, getState());
  enterRule(_localctx, 92, AGrEeParser::RuleOptParam);

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(782);
    antlrcpp::downCast<OptParamContext *>(_localctx)->name = ident();
    setState(783);
    match(AGrEeParser::T__12);
    setState(784);
    signedNum();
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- TrainingSecContext ------------------------------------------------------------------

AGrEeParser::TrainingSecContext::TrainingSecContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

tree::TerminalNode* AGrEeParser::TrainingSecContext::TRAINING() {
  return getToken(AGrEeParser::TRAINING, 0);
}

tree::TerminalNode* AGrEeParser::TrainingSecContext::WITH() {
  return getToken(AGrEeParser::WITH, 0);
}

std::vector<tree::TerminalNode *> AGrEeParser::TrainingSecContext::INT() {
  return getTokens(AGrEeParser::INT);
}

tree::TerminalNode* AGrEeParser::TrainingSecContext::INT(size_t i) {
  return getToken(AGrEeParser::INT, i);
}

std::vector<tree::TerminalNode *> AGrEeParser::TrainingSecContext::STEPS() {
  return getTokens(AGrEeParser::STEPS);
}

tree::TerminalNode* AGrEeParser::TrainingSecContext::STEPS(size_t i) {
  return getToken(AGrEeParser::STEPS, i);
}

tree::TerminalNode* AGrEeParser::TrainingSecContext::LOGGING() {
  return getToken(AGrEeParser::LOGGING, 0);
}

tree::TerminalNode* AGrEeParser::TrainingSecContext::EVERY() {
  return getToken(AGrEeParser::EVERY, 0);
}

tree::TerminalNode* AGrEeParser::TrainingSecContext::MAX() {
  return getToken(AGrEeParser::MAX, 0);
}

tree::TerminalNode* AGrEeParser::TrainingSecContext::NORM() {
  return getToken(AGrEeParser::NORM, 0);
}

AGrEeParser::NumberContext* AGrEeParser::TrainingSecContext::number() {
  return getRuleContext<AGrEeParser::NumberContext>(0);
}

AGrEeParser::GradClipContext* AGrEeParser::TrainingSecContext::gradClip() {
  return getRuleContext<AGrEeParser::GradClipContext>(0);
}

std::vector<tree::TerminalNode *> AGrEeParser::TrainingSecContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::TrainingSecContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}

AGrEeParser::TrackSecContext* AGrEeParser::TrainingSecContext::trackSec() {
  return getRuleContext<AGrEeParser::TrackSecContext>(0);
}


size_t AGrEeParser::TrainingSecContext::getRuleIndex() const {
  return AGrEeParser::RuleTrainingSec;
}

void AGrEeParser::TrainingSecContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterTrainingSec(this);
}

void AGrEeParser::TrainingSecContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitTrainingSec(this);
}


std::any AGrEeParser::TrainingSecContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitTrainingSec(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::TrainingSecContext* AGrEeParser::trainingSec() {
  TrainingSecContext *_localctx = _tracker.createInstance<TrainingSecContext>(_ctx, getState());
  enterRule(_localctx, 94, AGrEeParser::RuleTrainingSec);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(786);
    match(AGrEeParser::TRAINING);
    setState(787);
    match(AGrEeParser::WITH);
    setState(790);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (_la == AGrEeParser::INT) {
      setState(788);
      match(AGrEeParser::INT);
      setState(789);
      match(AGrEeParser::STEPS);
    }
    setState(796);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (_la == AGrEeParser::LOGGING) {
      setState(792);
      match(AGrEeParser::LOGGING);
      setState(793);
      match(AGrEeParser::EVERY);
      setState(794);
      match(AGrEeParser::INT);
      setState(795);
      match(AGrEeParser::STEPS);
    }
    setState(801);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (_la == AGrEeParser::MAX) {
      setState(798);
      match(AGrEeParser::MAX);
      setState(799);
      match(AGrEeParser::NORM);
      setState(800);
      number();
    }
    setState(804);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (_la == AGrEeParser::GRAD) {
      setState(803);
      gradClip();
    }
    setState(809);
    _errHandler->sync(this);
    _la = _input->LA(1);
    while (_la == AGrEeParser::NL) {
      setState(806);
      match(AGrEeParser::NL);
      setState(811);
      _errHandler->sync(this);
      _la = _input->LA(1);
    }
    setState(813);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (_la == AGrEeParser::TRACK) {
      setState(812);
      trackSec();
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- GradClipContext ------------------------------------------------------------------

AGrEeParser::GradClipContext::GradClipContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

tree::TerminalNode* AGrEeParser::GradClipContext::GRAD() {
  return getToken(AGrEeParser::GRAD, 0);
}

tree::TerminalNode* AGrEeParser::GradClipContext::CLIP() {
  return getToken(AGrEeParser::CLIP, 0);
}

tree::TerminalNode* AGrEeParser::GradClipContext::CONTRIBUTION() {
  return getToken(AGrEeParser::CONTRIBUTION, 0);
}

std::vector<AGrEeParser::GradValueContext *> AGrEeParser::GradClipContext::gradValue() {
  return getRuleContexts<AGrEeParser::GradValueContext>();
}

AGrEeParser::GradValueContext* AGrEeParser::GradClipContext::gradValue(size_t i) {
  return getRuleContext<AGrEeParser::GradValueContext>(i);
}

tree::TerminalNode* AGrEeParser::GradClipContext::NODE() {
  return getToken(AGrEeParser::NODE, 0);
}

std::vector<tree::TerminalNode *> AGrEeParser::GradClipContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::GradClipContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}


size_t AGrEeParser::GradClipContext::getRuleIndex() const {
  return AGrEeParser::RuleGradClip;
}

void AGrEeParser::GradClipContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterGradClip(this);
}

void AGrEeParser::GradClipContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitGradClip(this);
}


std::any AGrEeParser::GradClipContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitGradClip(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::GradClipContext* AGrEeParser::gradClip() {
  GradClipContext *_localctx = _tracker.createInstance<GradClipContext>(_ctx, getState());
  enterRule(_localctx, 96, AGrEeParser::RuleGradClip);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    size_t alt;
    enterOuterAlt(_localctx, 1);
    setState(815);
    match(AGrEeParser::GRAD);
    setState(816);
    match(AGrEeParser::CLIP);
    setState(819);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (_la == AGrEeParser::CONTRIBUTION) {
      setState(817);
      match(AGrEeParser::CONTRIBUTION);
      setState(818);
      gradValue();
    }
    setState(823);
    _errHandler->sync(this);

    _la = _input->LA(1);
    if (_la == AGrEeParser::NODE) {
      setState(821);
      match(AGrEeParser::NODE);
      setState(822);
      gradValue();
    }
    setState(828);
    _errHandler->sync(this);
    alt = getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 118, _ctx);
    while (alt != 2 && alt != atn::ATN::INVALID_ALT_NUMBER) {
      if (alt == 1) {
        setState(825);
        match(AGrEeParser::NL); 
      }
      setState(830);
      _errHandler->sync(this);
      alt = getInterpreter<atn::ParserATNSimulator>()->adaptivePredict(_input, 118, _ctx);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- GradValueContext ------------------------------------------------------------------

AGrEeParser::GradValueContext::GradValueContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

tree::TerminalNode* AGrEeParser::GradValueContext::OFF() {
  return getToken(AGrEeParser::OFF, 0);
}

tree::TerminalNode* AGrEeParser::GradValueContext::INF() {
  return getToken(AGrEeParser::INF, 0);
}

AGrEeParser::NumberContext* AGrEeParser::GradValueContext::number() {
  return getRuleContext<AGrEeParser::NumberContext>(0);
}


size_t AGrEeParser::GradValueContext::getRuleIndex() const {
  return AGrEeParser::RuleGradValue;
}

void AGrEeParser::GradValueContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterGradValue(this);
}

void AGrEeParser::GradValueContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitGradValue(this);
}


std::any AGrEeParser::GradValueContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitGradValue(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::GradValueContext* AGrEeParser::gradValue() {
  GradValueContext *_localctx = _tracker.createInstance<GradValueContext>(_ctx, getState());
  enterRule(_localctx, 98, AGrEeParser::RuleGradValue);

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    setState(834);
    _errHandler->sync(this);
    switch (_input->LA(1)) {
      case AGrEeParser::OFF: {
        enterOuterAlt(_localctx, 1);
        setState(831);
        match(AGrEeParser::OFF);
        break;
      }

      case AGrEeParser::INF: {
        enterOuterAlt(_localctx, 2);
        setState(832);
        match(AGrEeParser::INF);
        break;
      }

      case AGrEeParser::FLOAT:
      case AGrEeParser::INT: {
        enterOuterAlt(_localctx, 3);
        setState(833);
        number();
        break;
      }

    default:
      throw NoViableAltException(this);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- TrackSecContext ------------------------------------------------------------------

AGrEeParser::TrackSecContext::TrackSecContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

tree::TerminalNode* AGrEeParser::TrackSecContext::TRACK() {
  return getToken(AGrEeParser::TRACK, 0);
}

AGrEeParser::TensorListContext* AGrEeParser::TrackSecContext::tensorList() {
  return getRuleContext<AGrEeParser::TensorListContext>(0);
}

std::vector<tree::TerminalNode *> AGrEeParser::TrackSecContext::NL() {
  return getTokens(AGrEeParser::NL);
}

tree::TerminalNode* AGrEeParser::TrackSecContext::NL(size_t i) {
  return getToken(AGrEeParser::NL, i);
}


size_t AGrEeParser::TrackSecContext::getRuleIndex() const {
  return AGrEeParser::RuleTrackSec;
}

void AGrEeParser::TrackSecContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterTrackSec(this);
}

void AGrEeParser::TrackSecContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitTrackSec(this);
}


std::any AGrEeParser::TrackSecContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitTrackSec(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::TrackSecContext* AGrEeParser::trackSec() {
  TrackSecContext *_localctx = _tracker.createInstance<TrackSecContext>(_ctx, getState());
  enterRule(_localctx, 100, AGrEeParser::RuleTrackSec);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(836);
    match(AGrEeParser::TRACK);
    setState(837);
    match(AGrEeParser::T__0);
    setState(838);
    tensorList();
    setState(842);
    _errHandler->sync(this);
    _la = _input->LA(1);
    while (_la == AGrEeParser::NL) {
      setState(839);
      match(AGrEeParser::NL);
      setState(844);
      _errHandler->sync(this);
      _la = _input->LA(1);
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

//----------------- IdentContext ------------------------------------------------------------------

AGrEeParser::IdentContext::IdentContext(ParserRuleContext *parent, size_t invokingState)
  : ParserRuleContext(parent, invokingState) {
}

tree::TerminalNode* AGrEeParser::IdentContext::ID() {
  return getToken(AGrEeParser::ID, 0);
}

tree::TerminalNode* AGrEeParser::IdentContext::WITH() {
  return getToken(AGrEeParser::WITH, 0);
}

tree::TerminalNode* AGrEeParser::IdentContext::SEED() {
  return getToken(AGrEeParser::SEED, 0);
}

tree::TerminalNode* AGrEeParser::IdentContext::SCALE() {
  return getToken(AGrEeParser::SCALE, 0);
}

tree::TerminalNode* AGrEeParser::IdentContext::GRADLESS() {
  return getToken(AGrEeParser::GRADLESS, 0);
}

tree::TerminalNode* AGrEeParser::IdentContext::TOL() {
  return getToken(AGrEeParser::TOL, 0);
}

tree::TerminalNode* AGrEeParser::IdentContext::FOR() {
  return getToken(AGrEeParser::FOR, 0);
}

tree::TerminalNode* AGrEeParser::IdentContext::STEPS() {
  return getToken(AGrEeParser::STEPS, 0);
}

tree::TerminalNode* AGrEeParser::IdentContext::DO() {
  return getToken(AGrEeParser::DO, 0);
}

tree::TerminalNode* AGrEeParser::IdentContext::THROW() {
  return getToken(AGrEeParser::THROW, 0);
}

tree::TerminalNode* AGrEeParser::IdentContext::LOGGING() {
  return getToken(AGrEeParser::LOGGING, 0);
}

tree::TerminalNode* AGrEeParser::IdentContext::EVERY() {
  return getToken(AGrEeParser::EVERY, 0);
}

tree::TerminalNode* AGrEeParser::IdentContext::NORM() {
  return getToken(AGrEeParser::NORM, 0);
}

tree::TerminalNode* AGrEeParser::IdentContext::CLIP() {
  return getToken(AGrEeParser::CLIP, 0);
}

tree::TerminalNode* AGrEeParser::IdentContext::CONTRIBUTION() {
  return getToken(AGrEeParser::CONTRIBUTION, 0);
}

tree::TerminalNode* AGrEeParser::IdentContext::NODE() {
  return getToken(AGrEeParser::NODE, 0);
}

tree::TerminalNode* AGrEeParser::IdentContext::OFF() {
  return getToken(AGrEeParser::OFF, 0);
}

tree::TerminalNode* AGrEeParser::IdentContext::INF() {
  return getToken(AGrEeParser::INF, 0);
}


size_t AGrEeParser::IdentContext::getRuleIndex() const {
  return AGrEeParser::RuleIdent;
}

void AGrEeParser::IdentContext::enterRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->enterIdent(this);
}

void AGrEeParser::IdentContext::exitRule(tree::ParseTreeListener *listener) {
  auto parserListener = dynamic_cast<AGrEeListener *>(listener);
  if (parserListener != nullptr)
    parserListener->exitIdent(this);
}


std::any AGrEeParser::IdentContext::accept(tree::ParseTreeVisitor *visitor) {
  if (auto parserVisitor = dynamic_cast<AGrEeVisitor*>(visitor))
    return parserVisitor->visitIdent(this);
  else
    return visitor->visitChildren(this);
}

AGrEeParser::IdentContext* AGrEeParser::ident() {
  IdentContext *_localctx = _tracker.createInstance<IdentContext>(_ctx, getState());
  enterRule(_localctx, 102, AGrEeParser::RuleIdent);
  size_t _la = 0;

#if __cplusplus > 201703L
  auto onExit = finally([=, this] {
#else
  auto onExit = finally([=] {
#endif
    exitRule();
  });
  try {
    enterOuterAlt(_localctx, 1);
    setState(845);
    _la = _input->LA(1);
    if (!(((((_la - 43) & ~ 0x3fULL) == 0) &&
      ((1ULL << (_la - 43)) & 2251799813816319) != 0))) {
    _errHandler->recoverInline(this);
    }
    else {
      _errHandler->reportMatch(this);
      consume();
    }
   
  }
  catch (RecognitionException &e) {
    _errHandler->reportError(this, e);
    _localctx->exception = std::current_exception();
    _errHandler->recover(this, _localctx->exception);
  }

  return _localctx;
}

void AGrEeParser::initialize() {
#if ANTLR4_USE_THREAD_LOCAL_CACHE
  agreeParserInitialize();
#else
  ::antlr4::internal::call_once(agreeParserOnceFlag, agreeParserInitialize);
#endif
}
