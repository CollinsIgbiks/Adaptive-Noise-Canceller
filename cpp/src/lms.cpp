#include "anc/lms.hpp"

namespace anc {

template class LMS<float>;
template class LMS<double>;
template class NLMS<float>;
template class NLMS<double>;

}  // namespace anc