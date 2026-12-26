
#pragma once


#include "antlr4-runtime.h"
#include "AGrEeVisitor.h"


namespace logds::AGREE::lang {

/**
 * This class provides an empty implementation of AGrEeVisitor, which can be
 * extended to create a visitor which only needs to handle a subset of the available methods.
 */
class  AGrEeBaseVisitor : public AGrEeVisitor {
public:

  virtual std::any visitProgram(AGrEeParser::ProgramContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitInSec(AGrEeParser::InSecContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitParSec(AGrEeParser::ParSecContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitStatesSec(AGrEeParser::StatesSecContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitTensorDecl(AGrEeParser::TensorDeclContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitParDecl(AGrEeParser::ParDeclContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitMatrix(AGrEeParser::MatrixContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitRow(AGrEeParser::RowContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitShape(AGrEeParser::ShapeContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitDim(AGrEeParser::DimContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitBody(AGrEeParser::BodyContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitStatement(AGrEeParser::StatementContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitStmtEnd(AGrEeParser::StmtEndContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitAssignment(AGrEeParser::AssignmentContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitLhs(AGrEeParser::LhsContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitLoop(AGrEeParser::LoopContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitIfThenElse(AGrEeParser::IfThenElseContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitPlain(AGrEeParser::PlainContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitImplExpr(AGrEeParser::ImplExprContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitOrExpr(AGrEeParser::OrExprContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitAndExpr(AGrEeParser::AndExprContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitCmpExpr(AGrEeParser::CmpExprContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitAddExpr(AGrEeParser::AddExprContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitMulExpr(AGrEeParser::MulExprContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitProdExpr(AGrEeParser::ProdExprContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitNot(AGrEeParser::NotContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitReduce(AGrEeParser::ReduceContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitPower(AGrEeParser::PowerContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitReducer(AGrEeParser::ReducerContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitAxes(AGrEeParser::AxesContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitAxis(AGrEeParser::AxisContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitPowExpr(AGrEeParser::PowExprContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitPowArg(AGrEeParser::PowArgContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitPostfix(AGrEeParser::PostfixContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitIndexList(AGrEeParser::IndexListContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitIndexItem(AGrEeParser::IndexItemContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitSliceSpec(AGrEeParser::SliceSpecContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitNum(AGrEeParser::NumContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitCall(AGrEeParser::CallContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitName(AGrEeParser::NameContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitMathFn(AGrEeParser::MathFnContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitSqrt(AGrEeParser::SqrtContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitAbs(AGrEeParser::AbsContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitParen(AGrEeParser::ParenContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitClipBracket(AGrEeParser::ClipBracketContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitLiteral(AGrEeParser::LiteralContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitExprRow(AGrEeParser::ExprRowContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitFn(AGrEeParser::FnContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitCallArgs(AGrEeParser::CallArgsContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitExprList(AGrEeParser::ExprListContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitParamList(AGrEeParser::ParamListContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitParam(AGrEeParser::ParamContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitParamValue(AGrEeParser::ParamValueContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitListItem(AGrEeParser::ListItemContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitCmpOp(AGrEeParser::CmpOpContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitSub(AGrEeParser::SubContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitSignedNum(AGrEeParser::SignedNumContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitNumber(AGrEeParser::NumberContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitOutSec(AGrEeParser::OutSecContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitOutItem(AGrEeParser::OutItemContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitTensorList(AGrEeParser::TensorListContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitOptParams(AGrEeParser::OptParamsContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitOptParam(AGrEeParser::OptParamContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitTrainingSec(AGrEeParser::TrainingSecContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitGradClip(AGrEeParser::GradClipContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitGradValue(AGrEeParser::GradValueContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitTrackSec(AGrEeParser::TrackSecContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitParamName(AGrEeParser::ParamNameContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitParamWord(AGrEeParser::ParamWordContext *ctx) override {
    return visitChildren(ctx);
  }

  virtual std::any visitIdent(AGrEeParser::IdentContext *ctx) override {
    return visitChildren(ctx);
  }


};

}  // namespace logds::AGREE::lang
