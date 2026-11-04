// losses.hpp - umbrella header: including it registers every loss (one header per loss under losses/).
#pragma once
#include "losses/loss_function.hpp"
#include "losses/MaeLoss.hpp"
#include "losses/CrossEntropyLoss.hpp"
#include "losses/FocalLoss.hpp"
#include "losses/HuberLoss.hpp"
#include "losses/KlDivergenceLogitsLoss.hpp"
#include "losses/SemanticConsistencyLoss.hpp"
#include "losses/FuzzyHingeLoss.hpp"
#include "losses/DiceF1Loss.hpp"
