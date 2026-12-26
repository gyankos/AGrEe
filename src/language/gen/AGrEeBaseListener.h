
#pragma once


#include "antlr4-runtime.h"
#include "AGrEeListener.h"


namespace logds::AGREE::lang {

/**
 * This class provides an empty implementation of AGrEeListener,
 * which can be extended to create a listener which only needs to handle a subset
 * of the available methods.
 */
class  AGrEeBaseListener : public AGrEeListener {
public:

  virtual void enterProgram(AGrEeParser::ProgramContext * /*ctx*/) override { }
  virtual void exitProgram(AGrEeParser::ProgramContext * /*ctx*/) override { }

  virtual void enterInSec(AGrEeParser::InSecContext * /*ctx*/) override { }
  virtual void exitInSec(AGrEeParser::InSecContext * /*ctx*/) override { }

  virtual void enterParSec(AGrEeParser::ParSecContext * /*ctx*/) override { }
  virtual void exitParSec(AGrEeParser::ParSecContext * /*ctx*/) override { }

  virtual void enterStatesSec(AGrEeParser::StatesSecContext * /*ctx*/) override { }
  virtual void exitStatesSec(AGrEeParser::StatesSecContext * /*ctx*/) override { }

  virtual void enterTensorDecl(AGrEeParser::TensorDeclContext * /*ctx*/) override { }
  virtual void exitTensorDecl(AGrEeParser::TensorDeclContext * /*ctx*/) override { }

  virtual void enterParDecl(AGrEeParser::ParDeclContext * /*ctx*/) override { }
  virtual void exitParDecl(AGrEeParser::ParDeclContext * /*ctx*/) override { }

  virtual void enterMatrix(AGrEeParser::MatrixContext * /*ctx*/) override { }
  virtual void exitMatrix(AGrEeParser::MatrixContext * /*ctx*/) override { }

  virtual void enterRow(AGrEeParser::RowContext * /*ctx*/) override { }
  virtual void exitRow(AGrEeParser::RowContext * /*ctx*/) override { }

  virtual void enterShape(AGrEeParser::ShapeContext * /*ctx*/) override { }
  virtual void exitShape(AGrEeParser::ShapeContext * /*ctx*/) override { }

  virtual void enterDim(AGrEeParser::DimContext * /*ctx*/) override { }
  virtual void exitDim(AGrEeParser::DimContext * /*ctx*/) override { }

  virtual void enterBody(AGrEeParser::BodyContext * /*ctx*/) override { }
  virtual void exitBody(AGrEeParser::BodyContext * /*ctx*/) override { }

  virtual void enterStatement(AGrEeParser::StatementContext * /*ctx*/) override { }
  virtual void exitStatement(AGrEeParser::StatementContext * /*ctx*/) override { }

  virtual void enterStmtEnd(AGrEeParser::StmtEndContext * /*ctx*/) override { }
  virtual void exitStmtEnd(AGrEeParser::StmtEndContext * /*ctx*/) override { }

  virtual void enterAssignment(AGrEeParser::AssignmentContext * /*ctx*/) override { }
  virtual void exitAssignment(AGrEeParser::AssignmentContext * /*ctx*/) override { }

  virtual void enterLhs(AGrEeParser::LhsContext * /*ctx*/) override { }
  virtual void exitLhs(AGrEeParser::LhsContext * /*ctx*/) override { }

  virtual void enterLoop(AGrEeParser::LoopContext * /*ctx*/) override { }
  virtual void exitLoop(AGrEeParser::LoopContext * /*ctx*/) override { }

  virtual void enterIfThenElse(AGrEeParser::IfThenElseContext * /*ctx*/) override { }
  virtual void exitIfThenElse(AGrEeParser::IfThenElseContext * /*ctx*/) override { }

  virtual void enterPlain(AGrEeParser::PlainContext * /*ctx*/) override { }
  virtual void exitPlain(AGrEeParser::PlainContext * /*ctx*/) override { }

  virtual void enterImplExpr(AGrEeParser::ImplExprContext * /*ctx*/) override { }
  virtual void exitImplExpr(AGrEeParser::ImplExprContext * /*ctx*/) override { }

  virtual void enterOrExpr(AGrEeParser::OrExprContext * /*ctx*/) override { }
  virtual void exitOrExpr(AGrEeParser::OrExprContext * /*ctx*/) override { }

  virtual void enterAndExpr(AGrEeParser::AndExprContext * /*ctx*/) override { }
  virtual void exitAndExpr(AGrEeParser::AndExprContext * /*ctx*/) override { }

  virtual void enterCmpExpr(AGrEeParser::CmpExprContext * /*ctx*/) override { }
  virtual void exitCmpExpr(AGrEeParser::CmpExprContext * /*ctx*/) override { }

  virtual void enterAddExpr(AGrEeParser::AddExprContext * /*ctx*/) override { }
  virtual void exitAddExpr(AGrEeParser::AddExprContext * /*ctx*/) override { }

  virtual void enterMulExpr(AGrEeParser::MulExprContext * /*ctx*/) override { }
  virtual void exitMulExpr(AGrEeParser::MulExprContext * /*ctx*/) override { }

  virtual void enterProdExpr(AGrEeParser::ProdExprContext * /*ctx*/) override { }
  virtual void exitProdExpr(AGrEeParser::ProdExprContext * /*ctx*/) override { }

  virtual void enterNot(AGrEeParser::NotContext * /*ctx*/) override { }
  virtual void exitNot(AGrEeParser::NotContext * /*ctx*/) override { }

  virtual void enterReduce(AGrEeParser::ReduceContext * /*ctx*/) override { }
  virtual void exitReduce(AGrEeParser::ReduceContext * /*ctx*/) override { }

  virtual void enterPower(AGrEeParser::PowerContext * /*ctx*/) override { }
  virtual void exitPower(AGrEeParser::PowerContext * /*ctx*/) override { }

  virtual void enterReducer(AGrEeParser::ReducerContext * /*ctx*/) override { }
  virtual void exitReducer(AGrEeParser::ReducerContext * /*ctx*/) override { }

  virtual void enterAxes(AGrEeParser::AxesContext * /*ctx*/) override { }
  virtual void exitAxes(AGrEeParser::AxesContext * /*ctx*/) override { }

  virtual void enterAxis(AGrEeParser::AxisContext * /*ctx*/) override { }
  virtual void exitAxis(AGrEeParser::AxisContext * /*ctx*/) override { }

  virtual void enterPowExpr(AGrEeParser::PowExprContext * /*ctx*/) override { }
  virtual void exitPowExpr(AGrEeParser::PowExprContext * /*ctx*/) override { }

  virtual void enterPowArg(AGrEeParser::PowArgContext * /*ctx*/) override { }
  virtual void exitPowArg(AGrEeParser::PowArgContext * /*ctx*/) override { }

  virtual void enterPostfix(AGrEeParser::PostfixContext * /*ctx*/) override { }
  virtual void exitPostfix(AGrEeParser::PostfixContext * /*ctx*/) override { }

  virtual void enterIndexList(AGrEeParser::IndexListContext * /*ctx*/) override { }
  virtual void exitIndexList(AGrEeParser::IndexListContext * /*ctx*/) override { }

  virtual void enterIndexItem(AGrEeParser::IndexItemContext * /*ctx*/) override { }
  virtual void exitIndexItem(AGrEeParser::IndexItemContext * /*ctx*/) override { }

  virtual void enterSliceSpec(AGrEeParser::SliceSpecContext * /*ctx*/) override { }
  virtual void exitSliceSpec(AGrEeParser::SliceSpecContext * /*ctx*/) override { }

  virtual void enterNum(AGrEeParser::NumContext * /*ctx*/) override { }
  virtual void exitNum(AGrEeParser::NumContext * /*ctx*/) override { }

  virtual void enterCall(AGrEeParser::CallContext * /*ctx*/) override { }
  virtual void exitCall(AGrEeParser::CallContext * /*ctx*/) override { }

  virtual void enterName(AGrEeParser::NameContext * /*ctx*/) override { }
  virtual void exitName(AGrEeParser::NameContext * /*ctx*/) override { }

  virtual void enterMathFn(AGrEeParser::MathFnContext * /*ctx*/) override { }
  virtual void exitMathFn(AGrEeParser::MathFnContext * /*ctx*/) override { }

  virtual void enterSqrt(AGrEeParser::SqrtContext * /*ctx*/) override { }
  virtual void exitSqrt(AGrEeParser::SqrtContext * /*ctx*/) override { }

  virtual void enterAbs(AGrEeParser::AbsContext * /*ctx*/) override { }
  virtual void exitAbs(AGrEeParser::AbsContext * /*ctx*/) override { }

  virtual void enterParen(AGrEeParser::ParenContext * /*ctx*/) override { }
  virtual void exitParen(AGrEeParser::ParenContext * /*ctx*/) override { }

  virtual void enterClipBracket(AGrEeParser::ClipBracketContext * /*ctx*/) override { }
  virtual void exitClipBracket(AGrEeParser::ClipBracketContext * /*ctx*/) override { }

  virtual void enterLiteral(AGrEeParser::LiteralContext * /*ctx*/) override { }
  virtual void exitLiteral(AGrEeParser::LiteralContext * /*ctx*/) override { }

  virtual void enterExprRow(AGrEeParser::ExprRowContext * /*ctx*/) override { }
  virtual void exitExprRow(AGrEeParser::ExprRowContext * /*ctx*/) override { }

  virtual void enterFn(AGrEeParser::FnContext * /*ctx*/) override { }
  virtual void exitFn(AGrEeParser::FnContext * /*ctx*/) override { }

  virtual void enterCallArgs(AGrEeParser::CallArgsContext * /*ctx*/) override { }
  virtual void exitCallArgs(AGrEeParser::CallArgsContext * /*ctx*/) override { }

  virtual void enterExprList(AGrEeParser::ExprListContext * /*ctx*/) override { }
  virtual void exitExprList(AGrEeParser::ExprListContext * /*ctx*/) override { }

  virtual void enterParamList(AGrEeParser::ParamListContext * /*ctx*/) override { }
  virtual void exitParamList(AGrEeParser::ParamListContext * /*ctx*/) override { }

  virtual void enterParam(AGrEeParser::ParamContext * /*ctx*/) override { }
  virtual void exitParam(AGrEeParser::ParamContext * /*ctx*/) override { }

  virtual void enterParamValue(AGrEeParser::ParamValueContext * /*ctx*/) override { }
  virtual void exitParamValue(AGrEeParser::ParamValueContext * /*ctx*/) override { }

  virtual void enterListItem(AGrEeParser::ListItemContext * /*ctx*/) override { }
  virtual void exitListItem(AGrEeParser::ListItemContext * /*ctx*/) override { }

  virtual void enterCmpOp(AGrEeParser::CmpOpContext * /*ctx*/) override { }
  virtual void exitCmpOp(AGrEeParser::CmpOpContext * /*ctx*/) override { }

  virtual void enterSub(AGrEeParser::SubContext * /*ctx*/) override { }
  virtual void exitSub(AGrEeParser::SubContext * /*ctx*/) override { }

  virtual void enterSignedNum(AGrEeParser::SignedNumContext * /*ctx*/) override { }
  virtual void exitSignedNum(AGrEeParser::SignedNumContext * /*ctx*/) override { }

  virtual void enterNumber(AGrEeParser::NumberContext * /*ctx*/) override { }
  virtual void exitNumber(AGrEeParser::NumberContext * /*ctx*/) override { }

  virtual void enterOutSec(AGrEeParser::OutSecContext * /*ctx*/) override { }
  virtual void exitOutSec(AGrEeParser::OutSecContext * /*ctx*/) override { }

  virtual void enterOutItem(AGrEeParser::OutItemContext * /*ctx*/) override { }
  virtual void exitOutItem(AGrEeParser::OutItemContext * /*ctx*/) override { }

  virtual void enterTensorList(AGrEeParser::TensorListContext * /*ctx*/) override { }
  virtual void exitTensorList(AGrEeParser::TensorListContext * /*ctx*/) override { }

  virtual void enterOptParams(AGrEeParser::OptParamsContext * /*ctx*/) override { }
  virtual void exitOptParams(AGrEeParser::OptParamsContext * /*ctx*/) override { }

  virtual void enterOptParam(AGrEeParser::OptParamContext * /*ctx*/) override { }
  virtual void exitOptParam(AGrEeParser::OptParamContext * /*ctx*/) override { }

  virtual void enterTrainingSec(AGrEeParser::TrainingSecContext * /*ctx*/) override { }
  virtual void exitTrainingSec(AGrEeParser::TrainingSecContext * /*ctx*/) override { }

  virtual void enterGradClip(AGrEeParser::GradClipContext * /*ctx*/) override { }
  virtual void exitGradClip(AGrEeParser::GradClipContext * /*ctx*/) override { }

  virtual void enterGradValue(AGrEeParser::GradValueContext * /*ctx*/) override { }
  virtual void exitGradValue(AGrEeParser::GradValueContext * /*ctx*/) override { }

  virtual void enterTrackSec(AGrEeParser::TrackSecContext * /*ctx*/) override { }
  virtual void exitTrackSec(AGrEeParser::TrackSecContext * /*ctx*/) override { }

  virtual void enterParamName(AGrEeParser::ParamNameContext * /*ctx*/) override { }
  virtual void exitParamName(AGrEeParser::ParamNameContext * /*ctx*/) override { }

  virtual void enterParamWord(AGrEeParser::ParamWordContext * /*ctx*/) override { }
  virtual void exitParamWord(AGrEeParser::ParamWordContext * /*ctx*/) override { }

  virtual void enterIdent(AGrEeParser::IdentContext * /*ctx*/) override { }
  virtual void exitIdent(AGrEeParser::IdentContext * /*ctx*/) override { }


  virtual void enterEveryRule(antlr4::ParserRuleContext * /*ctx*/) override { }
  virtual void exitEveryRule(antlr4::ParserRuleContext * /*ctx*/) override { }
  virtual void visitTerminal(antlr4::tree::TerminalNode * /*node*/) override { }
  virtual void visitErrorNode(antlr4::tree::ErrorNode * /*node*/) override { }

};

}  // namespace logds::AGREE::lang
