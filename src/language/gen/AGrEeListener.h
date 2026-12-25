
#pragma once


#include "antlr4-runtime.h"
#include "AGrEeParser.h"


namespace logds::AGREE::lang {

/**
 * This interface defines an abstract listener for a parse tree produced by AGrEeParser.
 */
class  AGrEeListener : public antlr4::tree::ParseTreeListener {
public:

  virtual void enterProgram(AGrEeParser::ProgramContext *ctx) = 0;
  virtual void exitProgram(AGrEeParser::ProgramContext *ctx) = 0;

  virtual void enterInSec(AGrEeParser::InSecContext *ctx) = 0;
  virtual void exitInSec(AGrEeParser::InSecContext *ctx) = 0;

  virtual void enterParSec(AGrEeParser::ParSecContext *ctx) = 0;
  virtual void exitParSec(AGrEeParser::ParSecContext *ctx) = 0;

  virtual void enterStatesSec(AGrEeParser::StatesSecContext *ctx) = 0;
  virtual void exitStatesSec(AGrEeParser::StatesSecContext *ctx) = 0;

  virtual void enterTensorDecl(AGrEeParser::TensorDeclContext *ctx) = 0;
  virtual void exitTensorDecl(AGrEeParser::TensorDeclContext *ctx) = 0;

  virtual void enterParDecl(AGrEeParser::ParDeclContext *ctx) = 0;
  virtual void exitParDecl(AGrEeParser::ParDeclContext *ctx) = 0;

  virtual void enterMatrix(AGrEeParser::MatrixContext *ctx) = 0;
  virtual void exitMatrix(AGrEeParser::MatrixContext *ctx) = 0;

  virtual void enterRow(AGrEeParser::RowContext *ctx) = 0;
  virtual void exitRow(AGrEeParser::RowContext *ctx) = 0;

  virtual void enterShape(AGrEeParser::ShapeContext *ctx) = 0;
  virtual void exitShape(AGrEeParser::ShapeContext *ctx) = 0;

  virtual void enterDim(AGrEeParser::DimContext *ctx) = 0;
  virtual void exitDim(AGrEeParser::DimContext *ctx) = 0;

  virtual void enterBody(AGrEeParser::BodyContext *ctx) = 0;
  virtual void exitBody(AGrEeParser::BodyContext *ctx) = 0;

  virtual void enterStatement(AGrEeParser::StatementContext *ctx) = 0;
  virtual void exitStatement(AGrEeParser::StatementContext *ctx) = 0;

  virtual void enterStmtEnd(AGrEeParser::StmtEndContext *ctx) = 0;
  virtual void exitStmtEnd(AGrEeParser::StmtEndContext *ctx) = 0;

  virtual void enterAssignment(AGrEeParser::AssignmentContext *ctx) = 0;
  virtual void exitAssignment(AGrEeParser::AssignmentContext *ctx) = 0;

  virtual void enterLhs(AGrEeParser::LhsContext *ctx) = 0;
  virtual void exitLhs(AGrEeParser::LhsContext *ctx) = 0;

  virtual void enterLoop(AGrEeParser::LoopContext *ctx) = 0;
  virtual void exitLoop(AGrEeParser::LoopContext *ctx) = 0;

  virtual void enterIfThenElse(AGrEeParser::IfThenElseContext *ctx) = 0;
  virtual void exitIfThenElse(AGrEeParser::IfThenElseContext *ctx) = 0;

  virtual void enterPlain(AGrEeParser::PlainContext *ctx) = 0;
  virtual void exitPlain(AGrEeParser::PlainContext *ctx) = 0;

  virtual void enterImplExpr(AGrEeParser::ImplExprContext *ctx) = 0;
  virtual void exitImplExpr(AGrEeParser::ImplExprContext *ctx) = 0;

  virtual void enterOrExpr(AGrEeParser::OrExprContext *ctx) = 0;
  virtual void exitOrExpr(AGrEeParser::OrExprContext *ctx) = 0;

  virtual void enterAndExpr(AGrEeParser::AndExprContext *ctx) = 0;
  virtual void exitAndExpr(AGrEeParser::AndExprContext *ctx) = 0;

  virtual void enterCmpExpr(AGrEeParser::CmpExprContext *ctx) = 0;
  virtual void exitCmpExpr(AGrEeParser::CmpExprContext *ctx) = 0;

  virtual void enterAddExpr(AGrEeParser::AddExprContext *ctx) = 0;
  virtual void exitAddExpr(AGrEeParser::AddExprContext *ctx) = 0;

  virtual void enterMulExpr(AGrEeParser::MulExprContext *ctx) = 0;
  virtual void exitMulExpr(AGrEeParser::MulExprContext *ctx) = 0;

  virtual void enterProdExpr(AGrEeParser::ProdExprContext *ctx) = 0;
  virtual void exitProdExpr(AGrEeParser::ProdExprContext *ctx) = 0;

  virtual void enterNot(AGrEeParser::NotContext *ctx) = 0;
  virtual void exitNot(AGrEeParser::NotContext *ctx) = 0;

  virtual void enterReduce(AGrEeParser::ReduceContext *ctx) = 0;
  virtual void exitReduce(AGrEeParser::ReduceContext *ctx) = 0;

  virtual void enterPower(AGrEeParser::PowerContext *ctx) = 0;
  virtual void exitPower(AGrEeParser::PowerContext *ctx) = 0;

  virtual void enterReducer(AGrEeParser::ReducerContext *ctx) = 0;
  virtual void exitReducer(AGrEeParser::ReducerContext *ctx) = 0;

  virtual void enterAxes(AGrEeParser::AxesContext *ctx) = 0;
  virtual void exitAxes(AGrEeParser::AxesContext *ctx) = 0;

  virtual void enterAxis(AGrEeParser::AxisContext *ctx) = 0;
  virtual void exitAxis(AGrEeParser::AxisContext *ctx) = 0;

  virtual void enterPowExpr(AGrEeParser::PowExprContext *ctx) = 0;
  virtual void exitPowExpr(AGrEeParser::PowExprContext *ctx) = 0;

  virtual void enterPowArg(AGrEeParser::PowArgContext *ctx) = 0;
  virtual void exitPowArg(AGrEeParser::PowArgContext *ctx) = 0;

  virtual void enterPostfix(AGrEeParser::PostfixContext *ctx) = 0;
  virtual void exitPostfix(AGrEeParser::PostfixContext *ctx) = 0;

  virtual void enterIndexList(AGrEeParser::IndexListContext *ctx) = 0;
  virtual void exitIndexList(AGrEeParser::IndexListContext *ctx) = 0;

  virtual void enterIndexItem(AGrEeParser::IndexItemContext *ctx) = 0;
  virtual void exitIndexItem(AGrEeParser::IndexItemContext *ctx) = 0;

  virtual void enterSliceSpec(AGrEeParser::SliceSpecContext *ctx) = 0;
  virtual void exitSliceSpec(AGrEeParser::SliceSpecContext *ctx) = 0;

  virtual void enterNum(AGrEeParser::NumContext *ctx) = 0;
  virtual void exitNum(AGrEeParser::NumContext *ctx) = 0;

  virtual void enterCall(AGrEeParser::CallContext *ctx) = 0;
  virtual void exitCall(AGrEeParser::CallContext *ctx) = 0;

  virtual void enterName(AGrEeParser::NameContext *ctx) = 0;
  virtual void exitName(AGrEeParser::NameContext *ctx) = 0;

  virtual void enterMathFn(AGrEeParser::MathFnContext *ctx) = 0;
  virtual void exitMathFn(AGrEeParser::MathFnContext *ctx) = 0;

  virtual void enterSqrt(AGrEeParser::SqrtContext *ctx) = 0;
  virtual void exitSqrt(AGrEeParser::SqrtContext *ctx) = 0;

  virtual void enterAbs(AGrEeParser::AbsContext *ctx) = 0;
  virtual void exitAbs(AGrEeParser::AbsContext *ctx) = 0;

  virtual void enterParen(AGrEeParser::ParenContext *ctx) = 0;
  virtual void exitParen(AGrEeParser::ParenContext *ctx) = 0;

  virtual void enterClipBracket(AGrEeParser::ClipBracketContext *ctx) = 0;
  virtual void exitClipBracket(AGrEeParser::ClipBracketContext *ctx) = 0;

  virtual void enterLiteral(AGrEeParser::LiteralContext *ctx) = 0;
  virtual void exitLiteral(AGrEeParser::LiteralContext *ctx) = 0;

  virtual void enterExprRow(AGrEeParser::ExprRowContext *ctx) = 0;
  virtual void exitExprRow(AGrEeParser::ExprRowContext *ctx) = 0;

  virtual void enterFn(AGrEeParser::FnContext *ctx) = 0;
  virtual void exitFn(AGrEeParser::FnContext *ctx) = 0;

  virtual void enterCallArgs(AGrEeParser::CallArgsContext *ctx) = 0;
  virtual void exitCallArgs(AGrEeParser::CallArgsContext *ctx) = 0;

  virtual void enterExprList(AGrEeParser::ExprListContext *ctx) = 0;
  virtual void exitExprList(AGrEeParser::ExprListContext *ctx) = 0;

  virtual void enterParamList(AGrEeParser::ParamListContext *ctx) = 0;
  virtual void exitParamList(AGrEeParser::ParamListContext *ctx) = 0;

  virtual void enterParam(AGrEeParser::ParamContext *ctx) = 0;
  virtual void exitParam(AGrEeParser::ParamContext *ctx) = 0;

  virtual void enterParamValue(AGrEeParser::ParamValueContext *ctx) = 0;
  virtual void exitParamValue(AGrEeParser::ParamValueContext *ctx) = 0;

  virtual void enterListItem(AGrEeParser::ListItemContext *ctx) = 0;
  virtual void exitListItem(AGrEeParser::ListItemContext *ctx) = 0;

  virtual void enterCmpOp(AGrEeParser::CmpOpContext *ctx) = 0;
  virtual void exitCmpOp(AGrEeParser::CmpOpContext *ctx) = 0;

  virtual void enterSub(AGrEeParser::SubContext *ctx) = 0;
  virtual void exitSub(AGrEeParser::SubContext *ctx) = 0;

  virtual void enterSignedNum(AGrEeParser::SignedNumContext *ctx) = 0;
  virtual void exitSignedNum(AGrEeParser::SignedNumContext *ctx) = 0;

  virtual void enterNumber(AGrEeParser::NumberContext *ctx) = 0;
  virtual void exitNumber(AGrEeParser::NumberContext *ctx) = 0;

  virtual void enterOutSec(AGrEeParser::OutSecContext *ctx) = 0;
  virtual void exitOutSec(AGrEeParser::OutSecContext *ctx) = 0;

  virtual void enterOutItem(AGrEeParser::OutItemContext *ctx) = 0;
  virtual void exitOutItem(AGrEeParser::OutItemContext *ctx) = 0;

  virtual void enterTensorList(AGrEeParser::TensorListContext *ctx) = 0;
  virtual void exitTensorList(AGrEeParser::TensorListContext *ctx) = 0;

  virtual void enterOptParams(AGrEeParser::OptParamsContext *ctx) = 0;
  virtual void exitOptParams(AGrEeParser::OptParamsContext *ctx) = 0;

  virtual void enterOptParam(AGrEeParser::OptParamContext *ctx) = 0;
  virtual void exitOptParam(AGrEeParser::OptParamContext *ctx) = 0;

  virtual void enterTrainingSec(AGrEeParser::TrainingSecContext *ctx) = 0;
  virtual void exitTrainingSec(AGrEeParser::TrainingSecContext *ctx) = 0;

  virtual void enterGradClip(AGrEeParser::GradClipContext *ctx) = 0;
  virtual void exitGradClip(AGrEeParser::GradClipContext *ctx) = 0;

  virtual void enterGradValue(AGrEeParser::GradValueContext *ctx) = 0;
  virtual void exitGradValue(AGrEeParser::GradValueContext *ctx) = 0;

  virtual void enterTrackSec(AGrEeParser::TrackSecContext *ctx) = 0;
  virtual void exitTrackSec(AGrEeParser::TrackSecContext *ctx) = 0;

  virtual void enterParamName(AGrEeParser::ParamNameContext *ctx) = 0;
  virtual void exitParamName(AGrEeParser::ParamNameContext *ctx) = 0;

  virtual void enterParamWord(AGrEeParser::ParamWordContext *ctx) = 0;
  virtual void exitParamWord(AGrEeParser::ParamWordContext *ctx) = 0;

  virtual void enterIdent(AGrEeParser::IdentContext *ctx) = 0;
  virtual void exitIdent(AGrEeParser::IdentContext *ctx) = 0;


};

}  // namespace logds::AGREE::lang
