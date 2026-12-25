
#pragma once


#include "antlr4-runtime.h"


namespace logds::AGREE::lang {


class  AGrEeLexer : public antlr4::Lexer {
public:
  enum {
    T__0 = 1, T__1 = 2, T__2 = 3, T__3 = 4, T__4 = 5, T__5 = 6, T__6 = 7, 
    T__7 = 8, T__8 = 9, T__9 = 10, T__10 = 11, T__11 = 12, T__12 = 13, PROGRAM = 14, 
    IN = 15, PAR = 16, STATES = 17, OUT = 18, TRACK = 19, STATIC = 20, SEQUENCE = 21, 
    GRAD = 22, ZERO = 23, RAND = 24, FIXPOINT = 25, RECURRENT = 26, WARM_START = 27, 
    LOOP = 28, END = 29, TRAINING = 30, IF = 31, THEN = 32, ELSE = 33, DENSE = 34, 
    COO = 35, STREAM = 36, INT_T = 37, FLOAT_T = 38, TRUE = 39, FALSE = 40, 
    MAX = 41, MIN = 42, WITH = 43, SEED = 44, SCALE = 45, GRADLESS = 46, 
    TOL = 47, FOR = 48, STEPS = 49, DO = 50, THROW = 51, LOGGING = 52, EVERY = 53, 
    NORM = 54, CLIP = 55, CONTRIBUTION = 56, NODE = 57, OFF = 58, INF = 59, 
    SUM = 60, PROD = 61, FORALL = 62, EXISTS = 63, AND = 64, OR = 65, NOT = 66, 
    IMPL = 67, TAND = 68, TOR = 69, LAND = 70, LOR = 71, ODOT = 72, CDOT = 73, 
    DIV = 74, PLUS = 75, MINUS = 76, SQRT = 77, LN = 78, LOG2 = 79, LOG10 = 80, 
    TANH = 81, SUP2 = 82, BAR = 83, GE = 84, LE = 85, NE = 86, EQ = 87, 
    GT = 88, LT = 89, ASSIGN = 90, STRING = 91, FLOAT = 92, INT = 93, ID = 94, 
    NL = 95, COMMENT = 96, WS = 97, LINECONT = 98, EOF_DUMMY = 99
  };

  explicit AGrEeLexer(antlr4::CharStream *input);

  ~AGrEeLexer() override;


  std::string getGrammarFileName() const override;

  const std::vector<std::string>& getRuleNames() const override;

  const std::vector<std::string>& getChannelNames() const override;

  const std::vector<std::string>& getModeNames() const override;

  const antlr4::dfa::Vocabulary& getVocabulary() const override;

  antlr4::atn::SerializedATNView getSerializedATN() const override;

  const antlr4::atn::ATN& getATN() const override;

  // By default the static state used to implement the lexer is lazily initialized during the first
  // call to the constructor. You can call this function if you wish to initialize the static state
  // ahead of time.
  static void initialize();

private:

  // Individual action functions triggered by action() above.

  // Individual semantic predicate functions triggered by sempred() above.

};

}  // namespace logds::AGREE::lang
