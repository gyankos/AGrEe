
#pragma once


#include "antlr4-runtime.h"
#include "AGrEeParser.h"


namespace logds::AGREE::lang {

/**
 * This class defines an abstract visitor for a parse tree
 * produced by AGrEeParser.
 */
class  AGrEeVisitor : public antlr4::tree::AbstractParseTreeVisitor {
public:

  /**
   * Visit parse trees produced by AGrEeParser.
   */
    virtual std::any visitProgram(AGrEeParser::ProgramContext *context) = 0;

    virtual std::any visitInSec(AGrEeParser::InSecContext *context) = 0;

    virtual std::any visitParSec(AGrEeParser::ParSecContext *context) = 0;

    virtual std::any visitStatesSec(AGrEeParser::StatesSecContext *context) = 0;

    virtual std::any visitTensorDecl(AGrEeParser::TensorDeclContext *context) = 0;

    virtual std::any visitParDecl(AGrEeParser::ParDeclContext *context) = 0;

    virtual std::any visitMatrix(AGrEeParser::MatrixContext *context) = 0;

    virtual std::any visitRow(AGrEeParser::RowContext *context) = 0;

    virtual std::any visitShape(AGrEeParser::ShapeContext *context) = 0;

    virtual std::any visitDim(AGrEeParser::DimContext *context) = 0;

    virtual std::any visitBody(AGrEeParser::BodyContext *context) = 0;

    virtual std::any visitStatement(AGrEeParser::StatementContext *context) = 0;

    virtual std::any visitStmtEnd(AGrEeParser::StmtEndContext *context) = 0;

    virtual std::any visitAssignment(AGrEeParser::AssignmentContext *context) = 0;

    virtual std::any visitLhs(AGrEeParser::LhsContext *context) = 0;

    virtual std::any visitLoop(AGrEeParser::LoopContext *context) = 0;

    virtual std::any visitIfThenElse(AGrEeParser::IfThenElseContext *context) = 0;

    virtual std::any visitPlain(AGrEeParser::PlainContext *context) = 0;

    virtual std::any visitImplExpr(AGrEeParser::ImplExprContext *context) = 0;

    virtual std::any visitOrExpr(AGrEeParser::OrExprContext *context) = 0;

    virtual std::any visitAndExpr(AGrEeParser::AndExprContext *context) = 0;

    virtual std::any visitCmpExpr(AGrEeParser::CmpExprContext *context) = 0;

    virtual std::any visitAddExpr(AGrEeParser::AddExprContext *context) = 0;

    virtual std::any visitMulExpr(AGrEeParser::MulExprContext *context) = 0;

    virtual std::any visitProdExpr(AGrEeParser::ProdExprContext *context) = 0;

    virtual std::any visitNot(AGrEeParser::NotContext *context) = 0;

    virtual std::any visitReduce(AGrEeParser::ReduceContext *context) = 0;

    virtual std::any visitPower(AGrEeParser::PowerContext *context) = 0;

    virtual std::any visitReducer(AGrEeParser::ReducerContext *context) = 0;

    virtual std::any visitAxes(AGrEeParser::AxesContext *context) = 0;

    virtual std::any visitAxis(AGrEeParser::AxisContext *context) = 0;

    virtual std::any visitPowExpr(AGrEeParser::PowExprContext *context) = 0;

    virtual std::any visitPowArg(AGrEeParser::PowArgContext *context) = 0;

    virtual std::any visitPostfix(AGrEeParser::PostfixContext *context) = 0;

    virtual std::any visitIndexList(AGrEeParser::IndexListContext *context) = 0;

    virtual std::any visitIndexItem(AGrEeParser::IndexItemContext *context) = 0;

    virtual std::any visitSliceSpec(AGrEeParser::SliceSpecContext *context) = 0;

    virtual std::any visitNum(AGrEeParser::NumContext *context) = 0;

    virtual std::any visitCall(AGrEeParser::CallContext *context) = 0;

    virtual std::any visitName(AGrEeParser::NameContext *context) = 0;

    virtual std::any visitMathFn(AGrEeParser::MathFnContext *context) = 0;

    virtual std::any visitSqrt(AGrEeParser::SqrtContext *context) = 0;

    virtual std::any visitAbs(AGrEeParser::AbsContext *context) = 0;

    virtual std::any visitParen(AGrEeParser::ParenContext *context) = 0;

    virtual std::any visitClipBracket(AGrEeParser::ClipBracketContext *context) = 0;

    virtual std::any visitLiteral(AGrEeParser::LiteralContext *context) = 0;

    virtual std::any visitExprRow(AGrEeParser::ExprRowContext *context) = 0;

    virtual std::any visitFn(AGrEeParser::FnContext *context) = 0;

    virtual std::any visitCallArgs(AGrEeParser::CallArgsContext *context) = 0;

    virtual std::any visitExprList(AGrEeParser::ExprListContext *context) = 0;

    virtual std::any visitParamList(AGrEeParser::ParamListContext *context) = 0;

    virtual std::any visitParam(AGrEeParser::ParamContext *context) = 0;

    virtual std::any visitParamValue(AGrEeParser::ParamValueContext *context) = 0;

    virtual std::any visitListItem(AGrEeParser::ListItemContext *context) = 0;

    virtual std::any visitCmpOp(AGrEeParser::CmpOpContext *context) = 0;

    virtual std::any visitSub(AGrEeParser::SubContext *context) = 0;

    virtual std::any visitSignedNum(AGrEeParser::SignedNumContext *context) = 0;

    virtual std::any visitNumber(AGrEeParser::NumberContext *context) = 0;

    virtual std::any visitOutSec(AGrEeParser::OutSecContext *context) = 0;

    virtual std::any visitOutItem(AGrEeParser::OutItemContext *context) = 0;

    virtual std::any visitTensorList(AGrEeParser::TensorListContext *context) = 0;

    virtual std::any visitOptParams(AGrEeParser::OptParamsContext *context) = 0;

    virtual std::any visitOptParam(AGrEeParser::OptParamContext *context) = 0;

    virtual std::any visitTrainingSec(AGrEeParser::TrainingSecContext *context) = 0;

    virtual std::any visitGradClip(AGrEeParser::GradClipContext *context) = 0;

    virtual std::any visitGradValue(AGrEeParser::GradValueContext *context) = 0;

    virtual std::any visitTrackSec(AGrEeParser::TrackSecContext *context) = 0;

    virtual std::any visitParamName(AGrEeParser::ParamNameContext *context) = 0;

    virtual std::any visitParamWord(AGrEeParser::ParamWordContext *context) = 0;

    virtual std::any visitIdent(AGrEeParser::IdentContext *context) = 0;


};

}  // namespace logds::AGREE::lang
