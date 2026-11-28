// Copyright 2026 Xanadu Quantum Technologies Inc.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//     http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "Purl/IR/PurlOps.h"

#include "llvm/ADT/TypeSwitch.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"

#include "Purl/IR/PurlDialect.h"

#include "Purl/IR/PurlEnums.cpp.inc"
#define GET_OP_CLASSES
#include "Purl/IR/PurlOps.cpp.inc"

using namespace mlir;
using namespace catalyst::purl;

//===----------------------------------------------------------------------===//
// RenewOp
//===----------------------------------------------------------------------===//

LogicalResult RenewOp::verify()
{
    const size_t nActive = getActives().size();
    const size_t nPartner = getPartners().size();
    const size_t nOutActive = getOutActives().size();
    const size_t nOutPartner = getOutPartners().size();

    if (nOutActive != nActive)
        return emitOpError("expects |out_actives| == |actives|");

    if (getStrategy() == Strategy::refresh) {
        if (nPartner != 0)
            return emitOpError("`refresh` strategy takes no partner wires");
        if (nOutPartner != 0)
            return emitOpError("`refresh` strategy yields no partner wires");
        Block &prep = getPrep().front();
        if (prep.getNumArguments() != nActive)
            return emitOpError("`refresh` prep region must take one argument per "
                               "active wire");
        auto yield = cast<YieldOp>(prep.getTerminator());
        if (yield.getQubits().size() != nActive)
            return emitOpError("`refresh` prep region must yield one qubit per "
                               "active wire");
    }
    else { // migrate
        if (nPartner != nActive)
            return emitOpError("`migrate` strategy requires |partners| == |actives|");
        if (nOutPartner != nPartner)
            return emitOpError("`migrate` strategy requires |out_partners| == "
                               "|partners|");
    }
    return success();
}
