# cython: language_level=3, boundscheck=False, wraparound=False
import numpy as np
cimport numpy as np
cimport cython

# Reconstruct the same Floyd–Warshall path in depth-first order as algos.pyx.
# Stop copying after the requested prefix, without building Python edge lists.

cdef int fill_edges(const long[:, ::1] path, const long[:, :, ::1] features,
                    long[:, :, :, ::1] output, int source, int target,
                    int left, int right, int offset, int limit) nogil:
    cdef int middle, feature
    if offset == limit:
        return offset
    middle = path[left,right]
    if middle < 0:
        for feature in range(features.shape[2]):
            output[source,target,offset,feature] = features[left,right,feature]
        return offset + 1
    offset = fill_edges(path,features,output,source,target,left,middle,offset,limit)
    return fill_edges(path,features,output,source,target,middle,right,offset,limit)

def gen_edge_input(int max_dist, const long[:, ::1] path, const long[:, :, ::1] edge_feat):
    cdef int i,j,n=path.shape[0]
    result=np.full((n,n,max_dist,edge_feat.shape[2]),-1,dtype=np.int64)
    cdef long[:,:,:,::1] view=result
    with nogil:
        for i in range(n):
            for j in range(n):
                if i != j and path[i,j] != 510:
                    fill_edges(path,edge_feat,view,i,j,i,j,0,max_dist)
    return result
