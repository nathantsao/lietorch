import torch
import torch.nn.functional as F

try:
    import lietorch_backends
except ImportError:
    # CUDA/CPU extension not built (LIETORCH_NO_EXT=1): only the SYCL SE3 path is available
    lietorch_backends = None

try:
    # SYCL SE3 ops for XPU tensors (built with LIETORCH_SYCL=1)
    import lietorch_sycl as _sycl_backends
except ImportError:
    _sycl_backends = None

_SE3_GROUP_ID = 3


def _use_sycl(group_id, inputs):
    """ SE3 ops on XPU tensors use the SYCL backend when it is built """
    return _sycl_backends is not None and group_id == _SE3_GROUP_ID and any(t.is_xpu for t in inputs)


def _backend(group_id, inputs):
    return _sycl_backends if _use_sycl(group_id, inputs) else lietorch_backends



class GroupOp(torch.autograd.Function):
    """ group operation base class """

    @classmethod
    def forward(cls, ctx, group_id, *inputs):
        ctx.group_id = group_id
        ctx.save_for_backward(*inputs)
        out = getattr(_backend(group_id, inputs), cls.op_name)(group_id, *inputs)
        return out

    @classmethod
    def backward(cls, ctx, grad):
        error_str = "Backward operation not implemented for {}".format(cls)
        assert cls.backward_name is not None, error_str

        inputs = ctx.saved_tensors
        grad = grad.contiguous()
        backward_op = getattr(_backend(ctx.group_id, inputs), cls.backward_name)
        grad_inputs = backward_op(ctx.group_id, grad, *inputs)
        return (None, ) + tuple(grad_inputs)
        

class Exp(GroupOp):
    """ exponential map """
    op_name, backward_name = "expm", "expm_backward"

class Log(GroupOp):
    """ logarithm map """
    op_name, backward_name = "logm", "logm_backward"

class Inv(GroupOp):
    """ group inverse """
    op_name, backward_name = "inv", "inv_backward"

class Mul(GroupOp):
    """ group multiplication """
    op_name, backward_name = "mul", "mul_backward"

class Adj(GroupOp):
    """ adjoint operator """
    op_name, backward_name = "adj", "adj_backward"

class AdjT(GroupOp):
    """ adjoint operator """
    op_name, backward_name = "adjT", "adjT_backward"

class Act3(GroupOp):
    """ action on point """
    op_name, backward_name = "act", "act_backward"

class Act4(GroupOp):
    """ action on point """
    op_name, backward_name = "act4", "act4_backward"

class Jinv(GroupOp):
    """ adjoint operator """
    op_name, backward_name = "Jinv", None

class ToMatrix(GroupOp):
    """ convert to matrix representation """
    op_name, backward_name = "as_matrix", None




### conversion operations to/from Euclidean embeddings ###

class FromVec(torch.autograd.Function):
    """ convert vector into group object """

    @classmethod
    def forward(cls, ctx, group_id, *inputs):
        ctx.group_id = group_id
        ctx.save_for_backward(*inputs)
        return inputs[0]

    @classmethod
    def backward(cls, ctx, grad):
        inputs = ctx.saved_tensors
        J = lietorch_backends.projector(ctx.group_id, *inputs)
        return None, torch.matmul(grad.unsqueeze(-2), torch.linalg.pinv(J)).squeeze(-2)

class ToVec(torch.autograd.Function):
    """ convert group object to vector """

    @classmethod
    def forward(cls, ctx, group_id, *inputs):
        ctx.group_id = group_id
        ctx.save_for_backward(*inputs)
        return inputs[0]

    @classmethod
    def backward(cls, ctx, grad):
        inputs = ctx.saved_tensors
        J = lietorch_backends.projector(ctx.group_id, *inputs)
        return None, torch.matmul(grad.unsqueeze(-2), J).squeeze(-2)

