//! Zero-dependency Vulkan Compute GPU backend for SREE.
//! Dynamically loads `vulkan-1.dll` at runtime (no extra runtime DLLs needed).
//! Uploads quantized GGUF weight matrices once into VRAM (e.g. RTX 3050 6GB)
//! and dispatches Q4_K / Q6_K SPIR-V compute shaders.

#[cfg(windows)]
mod vulkan {
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::ptr;

    use crate::gguf::GgmlType;

    // Vulkan opaque/non-dispatchable handle types
    type VkInstance = usize;
    type VkPhysicalDevice = usize;
    type VkDevice = usize;
    type VkQueue = usize;
    type VkDeviceMemory = u64;
    type VkBuffer = u64;
    type VkShaderModule = u64;
    type VkDescriptorSetLayout = u64;
    type VkPipelineLayout = u64;
    type VkPipeline = u64;
    type VkDescriptorPool = u64;
    type VkDescriptorSet = u64;
    type VkCommandPool = u64;
    type VkCommandBuffer = usize;
    type VkFence = u64;
    type VkResult = i32;
    type VkBool32 = u32;

    const VK_SUCCESS: VkResult = 0;
    const VK_API_VERSION_1_2: u32 = (1 << 22) | (2 << 12);

    const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
    const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
    const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
    const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
    const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
    const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
    const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
    const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
    const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
    const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
    const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
    const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
    const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
    const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
    const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
    const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
    const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
    const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES: u32 = 1000177000;

    const VK_QUEUE_COMPUTE_BIT: u32 = 0x2;
    const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
    const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: u32 = 0x1;
    const VK_BUFFER_USAGE_TRANSFER_DST_BIT: u32 = 0x2;
    const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x20;
    const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x1;
    const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x2;
    const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x4;
    const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
    const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
    const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
    const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 0x2;
    const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 0x1;
    const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;

    static SPV_Q4_K: &[u8] = include_bytes!("../../shaders/matvec_q4_k.spv");
    static SPV_Q6_K: &[u8] = include_bytes!("../../shaders/matvec_q6_k.spv");

    #[repr(C)]
    struct VkApplicationInfo {
        s_type: u32,
        p_next: *const c_void,
        p_application_name: *const c_char,
        application_version: u32,
        p_engine_name: *const c_char,
        engine_version: u32,
        api_version: u32,
    }

    #[repr(C)]
    struct VkInstanceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        p_application_info: *const VkApplicationInfo,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const c_char,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const c_char,
    }

    #[repr(C)]
    struct VkPhysicalDeviceProperties {
        api_version: u32,
        driver_version: u32,
        vendor_id: u32,
        device_id: u32,
        device_type: u32,
        device_name: [c_char; 256],
        pipeline_cache_uuid: [u8; 16],
        // Large trailing padding to cover VkPhysicalDeviceLimits + SparseProperties
        _rest: [u8; 1024],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkQueueFamilyProperties {
        queue_flags: u32,
        queue_count: u32,
        timestamp_valid_bits: u32,
        min_image_transfer_granularity: [u32; 3],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkMemoryType {
        property_flags: u32,
        heap_index: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkMemoryHeap {
        size: u64,
        flags: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceMemoryProperties {
        memory_type_count: u32,
        memory_types: [VkMemoryType; 32],
        memory_heap_count: u32,
        memory_heaps: [VkMemoryHeap; 16],
    }

    #[repr(C)]
    struct VkPhysicalDevice8BitStorageFeatures {
        s_type: u32,
        p_next: *mut c_void,
        storage_buffer_8bit_access: VkBool32,
        uniform_and_storage_buffer_8bit_access: VkBool32,
        storage_push_constant_8: VkBool32,
    }

    #[repr(C)]
    struct VkDeviceQueueCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        queue_family_index: u32,
        queue_count: u32,
        p_queue_priorities: *const f32,
    }

    #[repr(C)]
    struct VkDeviceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        queue_create_info_count: u32,
        p_queue_create_infos: *const VkDeviceQueueCreateInfo,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const c_char,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const c_char,
        p_enabled_features: *const c_void,
    }

    #[repr(C)]
    struct VkBufferCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        size: u64,
        usage: u32,
        sharing_mode: u32,
        queue_family_index_count: u32,
        p_queue_family_indices: *const u32,
    }

    #[repr(C)]
    struct VkMemoryRequirements {
        size: u64,
        alignment: u64,
        memory_type_bits: u32,
    }

    #[repr(C)]
    struct VkMemoryAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        allocation_size: u64,
        memory_type_index: u32,
    }

    #[repr(C)]
    struct VkBufferCopy {
        src_offset: u64,
        dst_offset: u64,
        size: u64,
    }

    #[repr(C)]
    struct VkDescriptorSetLayoutBinding {
        binding: u32,
        descriptor_type: u32,
        descriptor_count: u32,
        stage_flags: u32,
        p_immutable_samplers: *const c_void,
    }

    #[repr(C)]
    struct VkDescriptorSetLayoutCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        binding_count: u32,
        p_bindings: *const VkDescriptorSetLayoutBinding,
    }

    #[repr(C)]
    struct VkPushConstantRange {
        stage_flags: u32,
        offset: u32,
        size: u32,
    }

    #[repr(C)]
    struct VkPipelineLayoutCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        set_layout_count: u32,
        p_set_layouts: *const VkDescriptorSetLayout,
        push_constant_range_count: u32,
        p_push_constant_ranges: *const VkPushConstantRange,
    }

    #[repr(C)]
    struct VkShaderModuleCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        code_size: usize,
        p_code: *const u32,
    }

    #[repr(C)]
    struct VkPipelineShaderStageCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        stage: u32,
        module: VkShaderModule,
        p_name: *const c_char,
        p_specialization_info: *const c_void,
    }

    #[repr(C)]
    struct VkComputePipelineCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        stage: VkPipelineShaderStageCreateInfo,
        layout: VkPipelineLayout,
        base_pipeline_handle: VkPipeline,
        base_pipeline_index: i32,
    }

    #[repr(C)]
    struct VkDescriptorPoolSize {
        ty: u32,
        descriptor_count: u32,
    }

    #[repr(C)]
    struct VkDescriptorPoolCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        max_sets: u32,
        pool_size_count: u32,
        p_pool_sizes: *const VkDescriptorPoolSize,
    }

    #[repr(C)]
    struct VkDescriptorSetAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        descriptor_pool: VkDescriptorPool,
        descriptor_set_count: u32,
        p_set_layouts: *const VkDescriptorSetLayout,
    }

    #[repr(C)]
    struct VkDescriptorBufferInfo {
        buffer: VkBuffer,
        offset: u64,
        range: u64,
    }

    #[repr(C)]
    struct VkWriteDescriptorSet {
        s_type: u32,
        p_next: *const c_void,
        dst_set: VkDescriptorSet,
        dst_binding: u32,
        dst_array_element: u32,
        descriptor_count: u32,
        descriptor_type: u32,
        p_image_info: *const c_void,
        p_buffer_info: *const VkDescriptorBufferInfo,
        p_texel_buffer_view: *const c_void,
    }

    #[repr(C)]
    struct VkCommandPoolCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        queue_family_index: u32,
    }

    #[repr(C)]
    struct VkCommandBufferAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        command_pool: VkCommandPool,
        level: u32,
        command_buffer_count: u32,
    }

    #[repr(C)]
    struct VkCommandBufferBeginInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        p_inheritance_info: *const c_void,
    }

    #[repr(C)]
    struct VkSubmitInfo {
        s_type: u32,
        p_next: *const c_void,
        wait_semaphore_count: u32,
        p_wait_semaphores: *const u64,
        p_wait_dst_stage_mask: *const u32,
        command_buffer_count: u32,
        p_command_buffers: *const VkCommandBuffer,
        signal_semaphore_count: u32,
        p_signal_semaphores: *const u64,
    }

    #[repr(C)]
    struct VkFenceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PushConstants {
        w_offset: u32,
        rows: u32,
        cols: u32,
        x_offset: u32,
        out_offset: u32,
    }

    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> isize;
        fn GetProcAddress(module: isize, name: *const c_char) -> *const c_void;
    }

    unsafe fn load_fn<T: Copy>(lib: isize, name: &str) -> Result<T, String> {
        let cname = CString::new(name).unwrap();
        let addr = GetProcAddress(lib, cname.as_ptr());
        if addr.is_null() {
            return Err(format!("Missing Vulkan symbol: {}", name));
        }
        Ok(std::mem::transmute_copy::<*const c_void, T>(&addr))
    }

    type FnCreateInstance = unsafe extern "system" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult;
    type FnEnumPhys = unsafe extern "system" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
    type FnGetPhysProps = unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties);
    type FnGetQueueProps = unsafe extern "system" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
    type FnGetMemProps = unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
    type FnCreateDevice = unsafe extern "system" fn(VkPhysicalDevice, *const VkDeviceCreateInfo, *const c_void, *mut VkDevice) -> VkResult;
    type FnGetDeviceQueue = unsafe extern "system" fn(VkDevice, u32, u32, *mut VkQueue);
    type FnCreateBuffer = unsafe extern "system" fn(VkDevice, *const VkBufferCreateInfo, *const c_void, *mut VkBuffer) -> VkResult;
    type FnDestroyBuffer = unsafe extern "system" fn(VkDevice, VkBuffer, *const c_void);
    type FnGetBufMemReq = unsafe extern "system" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
    type FnAllocMem = unsafe extern "system" fn(VkDevice, *const VkMemoryAllocateInfo, *const c_void, *mut VkDeviceMemory) -> VkResult;
    type FnFreeMem = unsafe extern "system" fn(VkDevice, VkDeviceMemory, *const c_void);
    type FnBindBufMem = unsafe extern "system" fn(VkDevice, VkBuffer, VkDeviceMemory, u64) -> VkResult;
    type FnMapMem = unsafe extern "system" fn(VkDevice, VkDeviceMemory, u64, u64, u32, *mut *mut c_void) -> VkResult;
    type FnUnmapMem = unsafe extern "system" fn(VkDevice, VkDeviceMemory);
    type FnCreateDescLayout = unsafe extern "system" fn(VkDevice, *const VkDescriptorSetLayoutCreateInfo, *const c_void, *mut VkDescriptorSetLayout) -> VkResult;
    type FnCreatePipeLayout = unsafe extern "system" fn(VkDevice, *const VkPipelineLayoutCreateInfo, *const c_void, *mut VkPipelineLayout) -> VkResult;
    type FnCreateShader = unsafe extern "system" fn(VkDevice, *const VkShaderModuleCreateInfo, *const c_void, *mut VkShaderModule) -> VkResult;
    type FnDestroyShader = unsafe extern "system" fn(VkDevice, VkShaderModule, *const c_void);
    type FnCreateComputePipes = unsafe extern "system" fn(VkDevice, u64, u32, *const VkComputePipelineCreateInfo, *const c_void, *mut VkPipeline) -> VkResult;
    type FnCreateDescPool = unsafe extern "system" fn(VkDevice, *const VkDescriptorPoolCreateInfo, *const c_void, *mut VkDescriptorPool) -> VkResult;
    type FnAllocDescSets = unsafe extern "system" fn(VkDevice, *const VkDescriptorSetAllocateInfo, *mut VkDescriptorSet) -> VkResult;
    type FnUpdateDescSets = unsafe extern "system" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);
    type FnCreateCmdPool = unsafe extern "system" fn(VkDevice, *const VkCommandPoolCreateInfo, *const c_void, *mut VkCommandPool) -> VkResult;
    type FnAllocCmdBufs = unsafe extern "system" fn(VkDevice, *const VkCommandBufferAllocateInfo, *mut VkCommandBuffer) -> VkResult;
    type FnResetCmdBuf = unsafe extern "system" fn(VkCommandBuffer, u32) -> VkResult;
    type FnBeginCmdBuf = unsafe extern "system" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
    type FnEndCmdBuf = unsafe extern "system" fn(VkCommandBuffer) -> VkResult;
    type FnCmdCopyBuf = unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkBuffer, u32, *const VkBufferCopy);
    type FnCmdBindPipe = unsafe extern "system" fn(VkCommandBuffer, u32, VkPipeline);
    type FnCmdBindDesc = unsafe extern "system" fn(VkCommandBuffer, u32, VkPipelineLayout, u32, u32, *const VkDescriptorSet, u32, *const u32);
    type FnCmdPushConst = unsafe extern "system" fn(VkCommandBuffer, VkPipelineLayout, u32, u32, u32, *const c_void);
    type FnCmdDispatch = unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32);
    type FnCreateFence = unsafe extern "system" fn(VkDevice, *const VkFenceCreateInfo, *const c_void, *mut VkFence) -> VkResult;
    type FnResetFences = unsafe extern "system" fn(VkDevice, u32, *const VkFence) -> VkResult;
    type FnWaitForFences = unsafe extern "system" fn(VkDevice, u32, *const VkFence, VkBool32, u64) -> VkResult;
    type FnQueueSubmit = unsafe extern "system" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult;
    type FnDeviceWaitIdle = unsafe extern "system" fn(VkDevice) -> VkResult;
    type FnDestroyDevice = unsafe extern "system" fn(VkDevice, *const c_void);
    type FnDestroyInstance = unsafe extern "system" fn(VkInstance, *const c_void);

    pub struct VulkanBackend {
        pub device_name: String,
        instance: VkInstance,
        device: VkDevice,
        queue: VkQueue,
        w_buf: VkBuffer,
        w_mem: VkDeviceMemory,
        x_buf: VkBuffer,
        x_mem: VkDeviceMemory,
        x_ptr: *mut f32,
        y_buf: VkBuffer,
        y_mem: VkDeviceMemory,
        y_ptr: *mut f32,
        pipe_layout: VkPipelineLayout,
        pipe_q4_k: VkPipeline,
        pipe_q6_k: VkPipeline,
        desc_set: VkDescriptorSet,
        cmd_buf: VkCommandBuffer,
        fence: VkFence,
        // Function pointers
        vk_reset_cmd: FnResetCmdBuf,
        vk_begin_cmd: FnBeginCmdBuf,
        vk_end_cmd: FnEndCmdBuf,
        vk_cmd_bind_pipe: FnCmdBindPipe,
        vk_cmd_bind_desc: FnCmdBindDesc,
        vk_cmd_push_const: FnCmdPushConst,
        vk_cmd_dispatch: FnCmdDispatch,
        vk_reset_fences: FnResetFences,
        vk_wait_fences: FnWaitForFences,
        vk_queue_submit: FnQueueSubmit,
        vk_device_wait_idle: FnDeviceWaitIdle,
        vk_destroy_buf: FnDestroyBuffer,
        vk_free_mem: FnFreeMem,
        vk_destroy_device: FnDestroyDevice,
        vk_destroy_instance: FnDestroyInstance,
    }

    unsafe impl Send for VulkanBackend {}
    unsafe impl Sync for VulkanBackend {}

    impl VulkanBackend {
        pub fn new(gguf_bytes: &[u8]) -> Result<Self, String> {
            unsafe {
                let lib_name = CString::new("vulkan-1.dll").unwrap();
                let lib = LoadLibraryA(lib_name.as_ptr());
                if lib == 0 {
                    return Err("vulkan-1.dll not found".to_string());
                }

                let vk_create_instance: FnCreateInstance = load_fn(lib, "vkCreateInstance")?;
                let vk_enum_phys: FnEnumPhys = load_fn(lib, "vkEnumeratePhysicalDevices")?;
                let vk_get_phys_props: FnGetPhysProps = load_fn(lib, "vkGetPhysicalDeviceProperties")?;
                let vk_get_queue_props: FnGetQueueProps = load_fn(lib, "vkGetPhysicalDeviceQueueFamilyProperties")?;
                let vk_get_mem_props: FnGetMemProps = load_fn(lib, "vkGetPhysicalDeviceMemoryProperties")?;
                let vk_create_device: FnCreateDevice = load_fn(lib, "vkCreateDevice")?;
                let vk_get_device_queue: FnGetDeviceQueue = load_fn(lib, "vkGetDeviceQueue")?;
                let vk_create_buffer: FnCreateBuffer = load_fn(lib, "vkCreateBuffer")?;
                let vk_destroy_buf: FnDestroyBuffer = load_fn(lib, "vkDestroyBuffer")?;
                let vk_get_buf_mem_req: FnGetBufMemReq = load_fn(lib, "vkGetBufferMemoryRequirements")?;
                let vk_alloc_mem: FnAllocMem = load_fn(lib, "vkAllocateMemory")?;
                let vk_free_mem: FnFreeMem = load_fn(lib, "vkFreeMemory")?;
                let vk_bind_buf_mem: FnBindBufMem = load_fn(lib, "vkBindBufferMemory")?;
                let vk_map_mem: FnMapMem = load_fn(lib, "vkMapMemory")?;
                let vk_unmap_mem: FnUnmapMem = load_fn(lib, "vkUnmapMemory")?;
                let vk_create_desc_layout: FnCreateDescLayout = load_fn(lib, "vkCreateDescriptorSetLayout")?;
                let vk_create_pipe_layout: FnCreatePipeLayout = load_fn(lib, "vkCreatePipelineLayout")?;
                let vk_create_shader: FnCreateShader = load_fn(lib, "vkCreateShaderModule")?;
                let vk_destroy_shader: FnDestroyShader = load_fn(lib, "vkDestroyShaderModule")?;
                let vk_create_compute_pipes: FnCreateComputePipes = load_fn(lib, "vkCreateComputePipelines")?;
                let vk_create_desc_pool: FnCreateDescPool = load_fn(lib, "vkCreateDescriptorPool")?;
                let vk_alloc_desc_sets: FnAllocDescSets = load_fn(lib, "vkAllocateDescriptorSets")?;
                let vk_update_desc_sets: FnUpdateDescSets = load_fn(lib, "vkUpdateDescriptorSets")?;
                let vk_create_cmd_pool: FnCreateCmdPool = load_fn(lib, "vkCreateCommandPool")?;
                let vk_alloc_cmd_bufs: FnAllocCmdBufs = load_fn(lib, "vkAllocateCommandBuffers")?;
                let vk_reset_cmd: FnResetCmdBuf = load_fn(lib, "vkResetCommandBuffer")?;
                let vk_begin_cmd: FnBeginCmdBuf = load_fn(lib, "vkBeginCommandBuffer")?;
                let vk_end_cmd: FnEndCmdBuf = load_fn(lib, "vkEndCommandBuffer")?;
                let vk_cmd_copy_buf: FnCmdCopyBuf = load_fn(lib, "vkCmdCopyBuffer")?;
                let vk_cmd_bind_pipe: FnCmdBindPipe = load_fn(lib, "vkCmdBindPipeline")?;
                let vk_cmd_bind_desc: FnCmdBindDesc = load_fn(lib, "vkCmdBindDescriptorSets")?;
                let vk_cmd_push_const: FnCmdPushConst = load_fn(lib, "vkCmdPushConstants")?;
                let vk_cmd_dispatch: FnCmdDispatch = load_fn(lib, "vkCmdDispatch")?;
                let vk_create_fence: FnCreateFence = load_fn(lib, "vkCreateFence")?;
                let vk_reset_fences: FnResetFences = load_fn(lib, "vkResetFences")?;
                let vk_wait_fences: FnWaitForFences = load_fn(lib, "vkWaitForFences")?;
                let vk_queue_submit: FnQueueSubmit = load_fn(lib, "vkQueueSubmit")?;
                let vk_device_wait_idle: FnDeviceWaitIdle = load_fn(lib, "vkDeviceWaitIdle")?;
                let vk_destroy_device: FnDestroyDevice = load_fn(lib, "vkDestroyDevice")?;
                let vk_destroy_instance: FnDestroyInstance = load_fn(lib, "vkDestroyInstance")?;

                let app_name = CString::new("SREE").unwrap();
                let app_info = VkApplicationInfo {
                    s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
                    p_next: ptr::null(),
                    p_application_name: app_name.as_ptr(),
                    application_version: 1,
                    p_engine_name: app_name.as_ptr(),
                    engine_version: 1,
                    api_version: VK_API_VERSION_1_2,
                };
                let inst_info = VkInstanceCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    p_application_info: &app_info,
                    enabled_layer_count: 0,
                    pp_enabled_layer_names: ptr::null(),
                    enabled_extension_count: 0,
                    pp_enabled_extension_names: ptr::null(),
                };
                let mut instance: VkInstance = 0;
                if vk_create_instance(&inst_info, ptr::null(), &mut instance) != VK_SUCCESS {
                    return Err("vkCreateInstance failed".to_string());
                }

                let mut dev_count: u32 = 0;
                vk_enum_phys(instance, &mut dev_count, ptr::null_mut());
                if dev_count == 0 {
                    return Err("No Vulkan GPU devices found".to_string());
                }
                let mut devs = vec![0usize; dev_count as usize];
                vk_enum_phys(instance, &mut dev_count, devs.as_mut_ptr());

                let mut chosen_phys = devs[0];
                let mut device_name = String::from("Vulkan GPU");
                for &pd in &devs {
                    let mut props: VkPhysicalDeviceProperties = std::mem::zeroed();
                    vk_get_phys_props(pd, &mut props);
                    let name = CStr::from_ptr(props.device_name.as_ptr())
                        .to_string_lossy()
                        .into_owned();
                    if props.device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU {
                        chosen_phys = pd;
                        device_name = name;
                        break;
                    }
                    if pd == devs[0] {
                        device_name = name;
                    }
                }

                let mut qf_count: u32 = 0;
                vk_get_queue_props(chosen_phys, &mut qf_count, ptr::null_mut());
                let mut qfs = vec![std::mem::zeroed::<VkQueueFamilyProperties>(); qf_count as usize];
                vk_get_queue_props(chosen_phys, &mut qf_count, qfs.as_mut_ptr());
                let queue_family = qfs
                    .iter()
                    .position(|q| (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0)
                    .ok_or("No compute queue family found")? as u32;

                let prio: f32 = 1.0;
                let q_info = VkDeviceQueueCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    queue_family_index: queue_family,
                    queue_count: 1,
                    p_queue_priorities: &prio,
                };

                let mut f8 = VkPhysicalDevice8BitStorageFeatures {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES,
                    p_next: ptr::null_mut(),
                    storage_buffer_8bit_access: 1,
                    uniform_and_storage_buffer_8bit_access: 0,
                    storage_push_constant_8: 0,
                };
                let dev_ext = CString::new("VK_KHR_8bit_storage").unwrap();
                let ext_ptrs = [dev_ext.as_ptr()];
                let dev_info = VkDeviceCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                    p_next: &mut f8 as *mut _ as *const c_void,
                    flags: 0,
                    queue_create_info_count: 1,
                    p_queue_create_infos: &q_info,
                    enabled_layer_count: 0,
                    pp_enabled_layer_names: ptr::null(),
                    enabled_extension_count: ext_ptrs.len() as u32,
                    pp_enabled_extension_names: ext_ptrs.as_ptr(),
                    p_enabled_features: ptr::null(),
                };
                let mut device: VkDevice = 0;
                if vk_create_device(chosen_phys, &dev_info, ptr::null(), &mut device) != VK_SUCCESS {
                    return Err("vkCreateDevice failed (GPU may lack VK_KHR_8bit_storage)".to_string());
                }

                let mut queue: VkQueue = 0;
                vk_get_device_queue(device, queue_family, 0, &mut queue);

                let mut mem_props: VkPhysicalDeviceMemoryProperties = std::mem::zeroed();
                vk_get_mem_props(chosen_phys, &mut mem_props);
                let find_mem = |type_bits: u32, req_flags: u32| -> Result<u32, String> {
                    for i in 0..mem_props.memory_type_count {
                        if (type_bits & (1 << i)) != 0
                            && (mem_props.memory_types[i as usize].property_flags & req_flags) == req_flags
                        {
                            return Ok(i);
                        }
                    }
                    Err("No suitable Vulkan memory type".to_string())
                };

                let create_buf = |size: u64, usage: u32, flags: u32| -> Result<(VkBuffer, VkDeviceMemory), String> {
                    let b_info = VkBufferCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                        p_next: ptr::null(),
                        flags: 0,
                        size,
                        usage,
                        sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
                        queue_family_index_count: 0,
                        p_queue_family_indices: ptr::null(),
                    };
                    let mut buf: VkBuffer = 0;
                    if vk_create_buffer(device, &b_info, ptr::null(), &mut buf) != VK_SUCCESS {
                        return Err("vkCreateBuffer failed".to_string());
                    }
                    let mut req: VkMemoryRequirements = std::mem::zeroed();
                    vk_get_buf_mem_req(device, buf, &mut req);
                    let mem_idx = find_mem(req.memory_type_bits, flags)?;
                    let a_info = VkMemoryAllocateInfo {
                        s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                        p_next: ptr::null(),
                        allocation_size: req.size,
                        memory_type_index: mem_idx,
                    };
                    let mut mem: VkDeviceMemory = 0;
                    if vk_alloc_mem(device, &a_info, ptr::null(), &mut mem) != VK_SUCCESS {
                        return Err("vkAllocateMemory failed (insufficient VRAM)".to_string());
                    }
                    vk_bind_buf_mem(device, buf, mem, 0);
                    Ok((buf, mem))
                };

                // Command pool & buffer
                let cp_info = VkCommandPoolCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                    queue_family_index: queue_family,
                };
                let mut cmd_pool: VkCommandPool = 0;
                if vk_create_cmd_pool(device, &cp_info, ptr::null(), &mut cmd_pool) != VK_SUCCESS {
                    return Err("vkCreateCommandPool failed".to_string());
                }
                let cb_alloc = VkCommandBufferAllocateInfo {
                    s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                    p_next: ptr::null(),
                    command_pool: cmd_pool,
                    level: 0,
                    command_buffer_count: 1,
                };
                let mut cmd_buf: VkCommandBuffer = 0;
                vk_alloc_cmd_bufs(device, &cb_alloc, &mut cmd_buf);

                let fence_info = VkFenceCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                };
                let mut fence: VkFence = 0;
                vk_create_fence(device, &fence_info, ptr::null(), &mut fence);

                // Allocate device-local VRAM buffer and upload GGUF weights ONCE via staging buffer
                let w_size = gguf_bytes.len() as u64;
                let (w_buf, w_mem) = create_buf(
                    w_size,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                )?;
                let (stg_buf, stg_mem) = create_buf(
                    w_size,
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                )?;
                let mut stg_ptr: *mut c_void = ptr::null_mut();
                vk_map_mem(device, stg_mem, 0, w_size, 0, &mut stg_ptr);
                ptr::copy_nonoverlapping(gguf_bytes.as_ptr(), stg_ptr as *mut u8, gguf_bytes.len());
                vk_unmap_mem(device, stg_mem);

                let begin = VkCommandBufferBeginInfo {
                    s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    p_next: ptr::null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    p_inheritance_info: ptr::null(),
                };
                vk_begin_cmd(cmd_buf, &begin);
                let copy = VkBufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: w_size,
                };
                vk_cmd_copy_buf(cmd_buf, stg_buf, w_buf, 1, &copy);
                vk_end_cmd(cmd_buf);
                let submit = VkSubmitInfo {
                    s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    p_next: ptr::null(),
                    wait_semaphore_count: 0,
                    p_wait_semaphores: ptr::null(),
                    p_wait_dst_stage_mask: ptr::null(),
                    command_buffer_count: 1,
                    p_command_buffers: &cmd_buf,
                    signal_semaphore_count: 0,
                    p_signal_semaphores: ptr::null(),
                };
                vk_queue_submit(queue, 1, &submit, fence);
                vk_wait_fences(device, 1, &fence, 1, u64::MAX);
                vk_destroy_buf(device, stg_buf, ptr::null());
                vk_free_mem(device, stg_mem, ptr::null());

                // Persistent mapped input (64 KiB) & output (512 KiB) buffers
                let x_size = 65536u64;
                let y_size = 524288u64;
                let (x_buf, x_mem) = create_buf(
                    x_size,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                )?;
                let (y_buf, y_mem) = create_buf(
                    y_size,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                )?;
                let mut x_void: *mut c_void = ptr::null_mut();
                let mut y_void: *mut c_void = ptr::null_mut();
                vk_map_mem(device, x_mem, 0, x_size, 0, &mut x_void);
                vk_map_mem(device, y_mem, 0, y_size, 0, &mut y_void);

                // Descriptor set layout (3 storage buffers)
                let bindings = [
                    VkDescriptorSetLayoutBinding { binding: 0, descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptor_count: 1, stage_flags: VK_SHADER_STAGE_COMPUTE_BIT, p_immutable_samplers: ptr::null() },
                    VkDescriptorSetLayoutBinding { binding: 1, descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptor_count: 1, stage_flags: VK_SHADER_STAGE_COMPUTE_BIT, p_immutable_samplers: ptr::null() },
                    VkDescriptorSetLayoutBinding { binding: 2, descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptor_count: 1, stage_flags: VK_SHADER_STAGE_COMPUTE_BIT, p_immutable_samplers: ptr::null() },
                ];
                let dsl_info = VkDescriptorSetLayoutCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    binding_count: 3,
                    p_bindings: bindings.as_ptr(),
                };
                let mut desc_layout: VkDescriptorSetLayout = 0;
                vk_create_desc_layout(device, &dsl_info, ptr::null(), &mut desc_layout);

                let pc_range = VkPushConstantRange {
                    stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                    offset: 0,
                    size: std::mem::size_of::<PushConstants>() as u32,
                };
                let pl_info = VkPipelineLayoutCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    set_layout_count: 1,
                    p_set_layouts: &desc_layout,
                    push_constant_range_count: 1,
                    p_push_constant_ranges: &pc_range,
                };
                let mut pipe_layout: VkPipelineLayout = 0;
                vk_create_pipe_layout(device, &pl_info, ptr::null(), &mut pipe_layout);

                let make_pipeline = |spv: &[u8]| -> Result<VkPipeline, String> {
                    let words: Vec<u32> = spv
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let sm_info = VkShaderModuleCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                        p_next: ptr::null(),
                        flags: 0,
                        code_size: spv.len(),
                        p_code: words.as_ptr(),
                    };
                    let mut sm: VkShaderModule = 0;
                    if vk_create_shader(device, &sm_info, ptr::null(), &mut sm) != VK_SUCCESS {
                        return Err("vkCreateShaderModule failed".to_string());
                    }
                    let entry = CString::new("main").unwrap();
                    let cp = VkComputePipelineCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                        p_next: ptr::null(),
                        flags: 0,
                        stage: VkPipelineShaderStageCreateInfo {
                            s_type: 18, // VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO
                            p_next: ptr::null(),
                            flags: 0,
                            stage: VK_SHADER_STAGE_COMPUTE_BIT,
                            module: sm,
                            p_name: entry.as_ptr(),
                            p_specialization_info: ptr::null(),
                        },
                        layout: pipe_layout,
                        base_pipeline_handle: 0,
                        base_pipeline_index: -1,
                    };
                    let mut pipe: VkPipeline = 0;
                    let res = vk_create_compute_pipes(device, 0, 1, &cp, ptr::null(), &mut pipe);
                    vk_destroy_shader(device, sm, ptr::null());
                    if res != VK_SUCCESS {
                        return Err("vkCreateComputePipelines failed".to_string());
                    }
                    Ok(pipe)
                };

                let pipe_q4_k = make_pipeline(SPV_Q4_K)?;
                let pipe_q6_k = make_pipeline(SPV_Q6_K)?;

                let pool_size = VkDescriptorPoolSize {
                    ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptor_count: 3,
                };
                let dp_info = VkDescriptorPoolCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    max_sets: 1,
                    pool_size_count: 1,
                    p_pool_sizes: &pool_size,
                };
                let mut desc_pool: VkDescriptorPool = 0;
                vk_create_desc_pool(device, &dp_info, ptr::null(), &mut desc_pool);
                let ds_alloc = VkDescriptorSetAllocateInfo {
                    s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                    p_next: ptr::null(),
                    descriptor_pool: desc_pool,
                    descriptor_set_count: 1,
                    p_set_layouts: &desc_layout,
                };
                let mut desc_set: VkDescriptorSet = 0;
                vk_alloc_desc_sets(device, &ds_alloc, &mut desc_set);

                let b0 = VkDescriptorBufferInfo { buffer: w_buf, offset: 0, range: w_size };
                let b1 = VkDescriptorBufferInfo { buffer: x_buf, offset: 0, range: x_size };
                let b2 = VkDescriptorBufferInfo { buffer: y_buf, offset: 0, range: y_size };
                let writes = [
                    VkWriteDescriptorSet { s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, p_next: ptr::null(), dst_set: desc_set, dst_binding: 0, dst_array_element: 0, descriptor_count: 1, descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, p_image_info: ptr::null(), p_buffer_info: &b0, p_texel_buffer_view: ptr::null() },
                    VkWriteDescriptorSet { s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, p_next: ptr::null(), dst_set: desc_set, dst_binding: 1, dst_array_element: 0, descriptor_count: 1, descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, p_image_info: ptr::null(), p_buffer_info: &b1, p_texel_buffer_view: ptr::null() },
                    VkWriteDescriptorSet { s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, p_next: ptr::null(), dst_set: desc_set, dst_binding: 2, dst_array_element: 0, descriptor_count: 1, descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, p_image_info: ptr::null(), p_buffer_info: &b2, p_texel_buffer_view: ptr::null() },
                ];
                vk_update_desc_sets(device, 3, writes.as_ptr(), 0, ptr::null());

                Ok(Self {
                    device_name,
                    instance,
                    device,
                    queue,
                    w_buf,
                    w_mem,
                    x_buf,
                    x_mem,
                    x_ptr: x_void as *mut f32,
                    y_buf,
                    y_mem,
                    y_ptr: y_void as *mut f32,
                    pipe_layout,
                    pipe_q4_k,
                    pipe_q6_k,
                    desc_set,
                    cmd_buf,
                    fence,
                    vk_reset_cmd,
                    vk_begin_cmd,
                    vk_end_cmd,
                    vk_cmd_bind_pipe,
                    vk_cmd_bind_desc,
                    vk_cmd_push_const,
                    vk_cmd_dispatch,
                    vk_reset_fences,
                    vk_wait_fences,
                    vk_queue_submit,
                    vk_device_wait_idle,
                    vk_destroy_buf,
                    vk_free_mem,
                    vk_destroy_device,
                    vk_destroy_instance,
                })
            }
        }

        pub fn matvec(
            &self,
            out: &mut [f32],
            w_offset: usize,
            ggml_type: GgmlType,
            x: &[f32],
            rows: usize,
            cols: usize,
        ) -> bool {
            let pipe = match ggml_type {
                GgmlType::Q4K => self.pipe_q4_k,
                GgmlType::Q6K => self.pipe_q6_k,
                _ => return false,
            };
            if x.len() > 16384 || rows > 131072 || cols % 256 != 0 {
                return false;
            }
            unsafe {
                ptr::copy_nonoverlapping(x.as_ptr(), self.x_ptr, x.len());
                (self.vk_reset_cmd)(self.cmd_buf, 0);
                let begin = VkCommandBufferBeginInfo {
                    s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    p_next: ptr::null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    p_inheritance_info: ptr::null(),
                };
                (self.vk_begin_cmd)(self.cmd_buf, &begin);
                (self.vk_cmd_bind_pipe)(self.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                (self.vk_cmd_bind_desc)(
                    self.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.pipe_layout,
                    0,
                    1,
                    &self.desc_set,
                    0,
                    ptr::null(),
                );
                let pc = PushConstants {
                    w_offset: w_offset as u32,
                    rows: rows as u32,
                    cols: cols as u32,
                    x_offset: 0,
                    out_offset: 0,
                };
                (self.vk_cmd_push_const)(
                    self.cmd_buf,
                    self.pipe_layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    std::mem::size_of::<PushConstants>() as u32,
                    &pc as *const _ as *const c_void,
                );
                (self.vk_cmd_dispatch)(self.cmd_buf, rows as u32, 1, 1);
                (self.vk_end_cmd)(self.cmd_buf);

                (self.vk_reset_fences)(self.device, 1, &self.fence);
                let submit = VkSubmitInfo {
                    s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    p_next: ptr::null(),
                    wait_semaphore_count: 0,
                    p_wait_semaphores: ptr::null(),
                    p_wait_dst_stage_mask: ptr::null(),
                    command_buffer_count: 1,
                    p_command_buffers: &self.cmd_buf,
                    signal_semaphore_count: 0,
                    p_signal_semaphores: ptr::null(),
                };
                if (self.vk_queue_submit)(self.queue, 1, &submit, self.fence) != VK_SUCCESS {
                    return false;
                }
                (self.vk_wait_fences)(self.device, 1, &self.fence, 1, u64::MAX);
                ptr::copy_nonoverlapping(self.y_ptr, out.as_mut_ptr(), rows);
                true
            }
        }
    }

    impl Drop for VulkanBackend {
        fn drop(&mut self) {
            unsafe {
                (self.vk_device_wait_idle)(self.device);
                (self.vk_destroy_buf)(self.device, self.w_buf, ptr::null());
                (self.vk_free_mem)(self.device, self.w_mem, ptr::null());
                (self.vk_destroy_buf)(self.device, self.x_buf, ptr::null());
                (self.vk_free_mem)(self.device, self.x_mem, ptr::null());
                (self.vk_destroy_buf)(self.device, self.y_buf, ptr::null());
                (self.vk_free_mem)(self.device, self.y_mem, ptr::null());
                (self.vk_destroy_device)(self.device, ptr::null());
                (self.vk_destroy_instance)(self.instance, ptr::null());
            }
        }
    }
}

#[cfg(windows)]
pub use vulkan::VulkanBackend;

#[cfg(not(windows))]
pub struct VulkanBackend {
    pub device_name: String,
}

#[cfg(not(windows))]
impl VulkanBackend {
    pub fn new(_gguf_bytes: &[u8]) -> Result<Self, String> {
        Err("Vulkan backend is currently Windows-only".to_string())
    }
    pub fn matvec(
        &self,
        _out: &mut [f32],
        _w_offset: usize,
        _ggml_type: crate::gguf::GgmlType,
        _x: &[f32],
        _rows: usize,
        _cols: usize,
    ) -> bool {
        false
    }
}
