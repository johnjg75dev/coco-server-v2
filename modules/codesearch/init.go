/* Copyright © INFINI LTD. All rights reserved.
 * Web: https://infinilabs.com
 * Email: hello#infini.ltd */

package codesearch

import (
	"infini.sh/framework/core/api"
	"infini.sh/framework/core/security"
)

const (
	Category = "coco"
	Resource = "code_search"
)

func init() {
	searchPerm := security.GetSimplePermission(Category, Resource, string(security.Search))
	managePerm := security.GetSimplePermission(Category, Resource, string(security.Update))
	security.GetOrInitPermissionKeys(searchPerm, managePerm)

	handler := &ProxyHandler{}
	api.HandleUIMethod(api.GET, "/code_search/proxy/*path", handler.Proxy, api.RequirePermission(searchPerm))
	api.HandleUIMethod(api.POST, "/code_search/proxy/*path", handler.Proxy, api.RequirePermission(managePerm))
	api.HandleUIMethod(api.DELETE, "/code_search/proxy/*path", handler.Proxy, api.RequirePermission(managePerm))
}
