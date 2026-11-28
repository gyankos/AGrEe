#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/model_common.hpp"

namespace logds::AGREE::coo::routes::experts {
const char* to_string(LoadError e) {
    switch (e) {
        case LoadError::Ok: return "ok"; case LoadError::CannotOpen: return "cannot open the file"; case LoadError::NotExperts: return "not an experts file"; case LoadError::NotStudent: return "not a student file";
        case LoadError::BadFeatures: return "bad feature line"; case LoadError::BadExpert: return "expected 'expert'"; case LoadError::BadExpertKey: return "bad expert key"; case LoadError::BadTimeModel: return "bad time model";
        case LoadError::BadOkModel: return "bad ok model"; case LoadError::BadTree: return "expected 'tree <nodes>'"; case LoadError::TruncatedTree: return "truncated tree"; case LoadError::BadStudent: return "bad student header";
        case LoadError::BadLayer: return "expected 'layer'"; case LoadError::LayerMismatch: return "layer size mismatch"; case LoadError::OutputWidth: return "output width is not the route count"; case LoadError::ReadError: return "read error"; case LoadError::NotGateway: return "not a gateway file"; case LoadError::BadGateway: return "bad gateway file"; case LoadError::BadGatewayClass: return "unknown gateway class"; case LoadError::BadBinary: return "malformed binary model file (sizes, offsets or node indices do not agree)"; case LoadError::BinaryVersion: return "unsupported binary model version or byte order";
    }
    return "?";
}

}  // namespace logds::AGREE::coo::routes::experts
