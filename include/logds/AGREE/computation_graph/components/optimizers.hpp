// optim.hpp - umbrella header: including it registers every optimiser (one header per optimiser under optim/).
#pragma once
#include "logds/AGREE/computation_graph/components/optimizers/optimizer.hpp"
#include "logds/AGREE/computation_graph/components/optimizers/AdamW.hpp"
#include "logds/AGREE/computation_graph/components/optimizers/SGDMomentum.hpp"
#include "logds/AGREE/computation_graph/components/optimizers/AdaGrad.hpp"
#include "logds/AGREE/computation_graph/components/optimizers/GradMax.hpp"
#include "logds/AGREE/computation_graph/components/optimizers/RMSprop.hpp"
#include "logds/AGREE/computation_graph/components/optimizers/Lion.hpp"
#include "logds/AGREE/computation_graph/components/optimizers/NeuroSymbolicLion.hpp"
