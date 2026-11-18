// losses.hpp - umbrella header: including it registers every loss (one header per loss under losses/).
#pragma once
#include "logds/AGREE/computation_graph/components/losses/loss_function.hpp"
#include "logds/AGREE/computation_graph/components/losses/MaeLoss.hpp"
#include "logds/AGREE/computation_graph/components/losses/CrossEntropyLoss.hpp"
#include "logds/AGREE/computation_graph/components/losses/FocalLoss.hpp"
#include "logds/AGREE/computation_graph/components/losses/HuberLoss.hpp"
#include "logds/AGREE/computation_graph/components/losses/KlDivergenceLogitsLoss.hpp"
#include "logds/AGREE/computation_graph/components/losses/SemanticConsistencyLoss.hpp"
#include "logds/AGREE/computation_graph/components/losses/FuzzyHingeLoss.hpp"
#include "logds/AGREE/computation_graph/components/losses/DiceF1Loss.hpp"
